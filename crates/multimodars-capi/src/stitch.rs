//! The stitch: joining an aligned pullback into the CCTA mesh its segment was removed from.

use crate::arrays::{put, put_mesh, string_out, MmMesh, MmPoints};
use crate::centerline::MmCenterline;
use crate::labeled_mesh::{labeled_out, MmLabeledMesh};
use crate::pullback::MmGeometry;
use crate::tree::MmVesselTree;
use crate::{
    boxed, coronary, expect_output, guard, handle, invalid, optional, release, slice,
    vessel_number, Failure, Messages,
};
use multimodars::ccta::labeled_mesh::{LabeledMesh, Vessel};
use multimodars::ccta::stitching::end_cuts::End;
use multimodars::ccta::stitching::stitch::{self, EndTarget, StitchSettings, StitchTree, Stitched};
use std::collections::BTreeMap;
use std::ffi::c_char;

/// In place of a slice: there is none, or the stitch is to find it.
pub const MM_NO_SLICE: i64 = i64::MIN;

/// Whether the proximal rim is the ostium: the stitch decides from the rim.
pub const MM_DECIDE: i32 = -1;

fn slice_out(slice: Option<usize>) -> i64 {
    slice.map_or(MM_NO_SLICE, |slice| slice as i64)
}

fn slice_in(slice: i64) -> Option<i64> {
    (slice != MM_NO_SLICE).then_some(slice)
}

fn yes_no_or_decide(value: i32, what: &str) -> Result<Option<bool>, Failure> {
    match value {
        MM_DECIDE => Ok(None),
        0 => Ok(Some(false)),
        1 => Ok(Some(true)),
        other => invalid(format!("{what} must be 0, 1 or MM_DECIDE, got {other}")),
    }
}

/// A branch of a coronary.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MmBranchKey {
    pub vessel: i32,
    pub branch_id: u32,
}

/// The branch a rim of the opening lies on, and the slice of the tree the stitch would cut
/// it at: `MM_NO_SLICE` if none has the whole rim on the opening's side.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MmEndTarget {
    pub vessel: i32,
    pub branch_id: u32,
    pub slice: i64,
}

fn end_target((vessel, branch_id, slice): EndTarget) -> MmEndTarget {
    MmEndTarget {
        vessel: vessel_number(vessel),
        branch_id,
        slice: slice_out(slice),
    }
}

/// What a stitch with a tree would cut.
#[repr(C)]
pub struct MmCutTargets {
    pub distal: MmEndTarget,
    /// 0 if the proximal rim is the ostium, which is not cut. `proximal` is then not set.
    pub has_proximal: i32,
    pub proximal: MmEndTarget,
    /// The side branches the stitch would try to connect again.
    pub side_branches: *mut MmBranchKey,
    pub side_branch_count: usize,
}

/// `stitch_cut_targets`: what `mm_stitch_ccta_to_intravascular` with a tree would cut, to
/// choose its slices before stitching. `proximal_is_ostium` is 1, 0 or `MM_DECIDE`.
/// `out` is freed with `mm_cut_targets_free`.
#[no_mangle]
pub unsafe extern "C" fn mm_stitch_cut_targets(
    iv_mesh: *const MmGeometry,
    labeled: *const MmLabeledMesh,
    tree: *const MmVesselTree,
    proximal_is_ostium: i32,
    out: *mut MmCutTargets,
) -> i32 {
    guard(|| {
        let iv_mesh = handle(iv_mesh, "iv_mesh")?;
        let labeled = handle(labeled, "labeled")?;
        let tree = handle(tree, "tree")?;
        let proximal_is_ostium = yes_no_or_decide(proximal_is_ostium, "proximal_is_ostium")?;
        expect_output(out, "out")?;
        let targets =
            stitch::stitch_cut_targets(&iv_mesh.0, &labeled.0, &tree.0, proximal_is_ostium)?;
        let side_branches: Vec<MmBranchKey> = targets
            .side_branches
            .iter()
            .map(|&(vessel, branch_id)| MmBranchKey {
                vessel: vessel_number(vessel),
                branch_id,
            })
            .collect();
        let none = MmEndTarget {
            vessel: 0,
            branch_id: 0,
            slice: MM_NO_SLICE,
        };
        put(
            out,
            MmCutTargets {
                distal: end_target(targets.distal),
                has_proximal: i32::from(targets.proximal.is_some()),
                proximal: targets.proximal.map_or(none, end_target),
                side_branch_count: side_branches.len(),
                side_branches: if side_branches.is_empty() {
                    std::ptr::null_mut()
                } else {
                    Box::into_raw(side_branches.into_boxed_slice()).cast()
                },
            },
        );
        Ok(())
    })
}

/// Frees the side branches of the targets and leaves none.
#[no_mangle]
pub unsafe extern "C" fn mm_cut_targets_free(targets: *mut MmCutTargets) {
    if let Some(targets) = targets.as_mut() {
        if !targets.side_branches.is_null() {
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                targets.side_branches,
                targets.side_branch_count,
            )));
        }
        targets.side_branches = std::ptr::null_mut();
        targets.side_branch_count = 0;
    }
}

/// How `mm_stitch_ccta_to_intravascular` joins the two meshes.
#[repr(C)]
pub struct MmStitchSettings {
    pub n_points_iv_cont: usize,
    /// 1 for `prox_start_mode="highest_z"`, 0 for `"nearest_iv"`.
    pub prox_highest_z: i32,
    pub dist_highest_z: i32,
    /// 1, 0 or `MM_DECIDE`.
    pub proximal_is_ostium: i32,
    pub clamp_overshoot: f64,
    pub boundary_point_ratio: f64,
    pub fillet_bulge: f64,
    pub fillet_layers: usize,
    pub seam_points_a: usize,
    pub seam_points_b: usize,
    /// The slice the proximal and the distal rim are cut at, `MM_NO_SLICE` to let the
    /// stitch find it. Only used with a tree.
    pub proximal_cut_slice: i64,
    pub distal_cut_slice: i64,
}

fn default_stitch_settings() -> MmStitchSettings {
    let defaults = StitchSettings::default();
    MmStitchSettings {
        n_points_iv_cont: defaults.n_points_iv_cont,
        prox_highest_z: i32::from(defaults.prox_highest_z),
        dist_highest_z: i32::from(defaults.dist_highest_z),
        proximal_is_ostium: MM_DECIDE,
        clamp_overshoot: defaults.clamp_overshoot,
        boundary_point_ratio: defaults.boundary_point_ratio,
        fillet_bulge: defaults.fillet_bulge,
        fillet_layers: defaults.fillet_layers,
        seam_points_a: defaults.seam_points_a,
        seam_points_b: defaults.seam_points_b,
        proximal_cut_slice: MM_NO_SLICE,
        distal_cut_slice: MM_NO_SLICE,
    }
}

/// The settings `stitch_ccta_to_intravascular` has in Python when none are given.
#[no_mangle]
pub unsafe extern "C" fn mm_stitch_settings_init(settings: *mut MmStitchSettings) {
    if !settings.is_null() {
        put(settings, default_stitch_settings());
    }
}

/// The slice a side branch is cut at, for `mm_stitch_ccta_to_intravascular`.
#[repr(C)]
pub struct MmBranchSlice {
    pub vessel: i32,
    pub branch_id: u32,
    pub slice: i64,
}

/// What a stitch made, and the mesh it was made from.
pub struct MmStitched {
    stitched: Stitched,
    labeled: LabeledMesh,
}

/// `stitch_ccta_to_intravascular`: joins the aligned pullback `iv_mesh` into the mesh its
/// segment was removed from (see `mm_remove_labeled_points_from_mesh` with two rims).
///
/// With `tree`, the tree of the mesh before the removal, the rims are cut clean at slices
/// of it and the side branches that left the removed segment are connected to the wall of
/// the pullback; `centerline_rca` and `centerline_lca` are then the whole centerlines the
/// tree was made with, and `branch_cut_slices` may name the slice for a side branch.
/// Without a tree (null) these are not used.
///
/// `settings` may be null. What it made is read with the `mm_stitched_` functions and
/// freed with `mm_stitched_free`.
#[no_mangle]
pub unsafe extern "C" fn mm_stitch_ccta_to_intravascular(
    iv_mesh: *const MmGeometry,
    labeled: *const MmLabeledMesh,
    tree: *const MmVesselTree,
    centerline_rca: *const MmCenterline,
    centerline_lca: *const MmCenterline,
    settings: *const MmStitchSettings,
    branch_cut_slices: *const MmBranchSlice,
    branch_cut_slice_count: usize,
    out: *mut *mut MmStitched,
) -> i32 {
    guard(|| {
        let iv_mesh = handle(iv_mesh, "iv_mesh")?;
        let labeled = handle(labeled, "labeled")?;
        let tree = optional(tree);
        let defaults = default_stitch_settings();
        let given = settings.as_ref().unwrap_or(&defaults);
        let mut chosen = BTreeMap::new();
        for branch in slice(
            branch_cut_slices,
            branch_cut_slice_count,
            "branch_cut_slices",
        )? {
            chosen.insert((coronary(branch.vessel)?, branch.branch_id), branch.slice);
        }
        expect_output(out, "out")?;

        let mut centerlines = BTreeMap::new();
        if let Some(rca) = optional(centerline_rca) {
            centerlines.insert(Vessel::Rca, &rca.0);
        }
        if let Some(lca) = optional(centerline_lca) {
            centerlines.insert(Vessel::Lca, &lca.0);
        }
        let with_tree = tree.map(|tree| StitchTree {
            tree: &tree.0,
            centerlines: &centerlines,
        });
        let settings = StitchSettings {
            n_points_iv_cont: given.n_points_iv_cont,
            prox_highest_z: given.prox_highest_z != 0,
            dist_highest_z: given.dist_highest_z != 0,
            proximal_is_ostium: yes_no_or_decide(given.proximal_is_ostium, "proximal_is_ostium")?,
            clamp_overshoot: given.clamp_overshoot,
            boundary_point_ratio: given.boundary_point_ratio,
            fillet_bulge: given.fillet_bulge,
            fillet_layers: given.fillet_layers,
            seam_points_a: given.seam_points_a,
            seam_points_b: given.seam_points_b,
            branch_cut_slices: if with_tree.is_some() {
                chosen
            } else {
                BTreeMap::new()
            },
            proximal_cut_slice: slice_in(given.proximal_cut_slice),
            distal_cut_slice: slice_in(given.distal_cut_slice),
        };
        let stitched = stitch::stitch_ccta_to_intravascular(
            &iv_mesh.0,
            &labeled.0,
            with_tree.as_ref(),
            &settings,
            &mut Messages,
        )?;
        put(
            out,
            boxed(MmStitched {
                stitched,
                labeled: labeled.0.clone(),
            }),
        );
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn mm_stitched_free(stitched: *mut MmStitched) {
    release(stitched);
}

/// The stitched mesh: `results["mesh"]` after a stitch in Python.
#[no_mangle]
pub unsafe extern "C" fn mm_stitched_mesh(stitched: *const MmStitched, out: *mut MmMesh) -> i32 {
    guard(|| {
        let stitched = handle(stitched, "stitched")?;
        put_mesh(out, &stitched.stitched.mesh)
    })
}

/// The stitched mesh with the labels of the mesh it was made from: a vertex that is still
/// at its place keeps its regions and its branch. The points of the pullback's lumen
/// become `"anomalous_points"` and join the region of `vessel`, the coronary the pullback
/// lies in. It has no rims.
#[no_mangle]
pub unsafe extern "C" fn mm_stitched_labeled_mesh(
    stitched: *const MmStitched,
    vessel: i32,
    out: *mut *mut MmLabeledMesh,
) -> i32 {
    guard(|| {
        let stitched = handle(stitched, "stitched")?;
        let vessel = coronary(vessel)?;
        expect_output(out, "out")?;
        let labels = stitch::stitched_labels(&stitched.labeled, &stitched.stitched, vessel);
        put(out, labeled_out(labels));
        Ok(())
    })
}

pub const MM_PROXIMAL: i32 = 0;
pub const MM_DISTAL: i32 = 1;

/// `results["cut_slices"]["proximal"]` or `["distal"]`: the slice an end was cut clean at,
/// `MM_NO_SLICE` if it was not cut.
#[no_mangle]
pub unsafe extern "C" fn mm_stitched_clean_end(
    stitched: *const MmStitched,
    end: i32,
    out: *mut i64,
) -> i32 {
    guard(|| {
        let stitched = handle(stitched, "stitched")?;
        let end = match end {
            MM_PROXIMAL => End::Proximal,
            MM_DISTAL => End::Distal,
            other => return invalid(format!("end must be MM_PROXIMAL or MM_DISTAL, got {other}")),
        };
        expect_output(out, "out")?;
        put(
            out,
            slice_out(stitched.stitched.clean_ends.get(&end).copied()),
        );
        Ok(())
    })
}

/// How many side branches were connected again.
#[no_mangle]
pub unsafe extern "C" fn mm_stitched_reconnected_count(
    stitched: *const MmStitched,
    out: *mut usize,
) -> i32 {
    guard(|| {
        let stitched = handle(stitched, "stitched")?;
        expect_output(out, "out")?;
        put(out, stitched.stitched.branch_cut_slices.len());
        Ok(())
    })
}

/// A side branch that was connected again and the slice it was cut at.
#[no_mangle]
pub unsafe extern "C" fn mm_stitched_reconnected(
    stitched: *const MmStitched,
    index: usize,
    out: *mut MmBranchSlice,
) -> i32 {
    guard(|| {
        let stitched = handle(stitched, "stitched")?;
        let branches = &stitched.stitched.branch_cut_slices;
        let Some(&((vessel, branch_id), slice)) = branches.get(index) else {
            return invalid(format!("branch {index} of {}", branches.len()));
        };
        expect_output(out, "out")?;
        put(
            out,
            MmBranchSlice {
                vessel: vessel_number(vessel),
                branch_id,
                slice: slice as i64,
            },
        );
        Ok(())
    })
}

/// How many side branches were left loose.
#[no_mangle]
pub unsafe extern "C" fn mm_stitched_not_reconnected_count(
    stitched: *const MmStitched,
    out: *mut usize,
) -> i32 {
    guard(|| {
        let stitched = handle(stitched, "stitched")?;
        expect_output(out, "out")?;
        put(out, stitched.stitched.not_reconnected.len());
        Ok(())
    })
}

/// A side branch that was left loose and why. The reason is freed with `mm_string_free`.
#[no_mangle]
pub unsafe extern "C" fn mm_stitched_not_reconnected(
    stitched: *const MmStitched,
    index: usize,
    out: *mut MmBranchKey,
    out_reason: *mut *mut c_char,
) -> i32 {
    guard(|| {
        let stitched = handle(stitched, "stitched")?;
        let loose = &stitched.stitched.not_reconnected;
        let Some(((vessel, branch_id), reason)) = loose.get(index) else {
            return invalid(format!("branch {index} of {}", loose.len()));
        };
        expect_output(out, "out")?;
        expect_output(out_reason, "out_reason")?;
        put(
            out,
            MmBranchKey {
                vessel: vessel_number(*vessel),
                branch_id: *branch_id,
            },
        );
        put(out_reason, string_out(reason));
        Ok(())
    })
}

pub const MM_PROX_BOUNDARY_POINTS: i32 = 0;
pub const MM_DIST_BOUNDARY_POINTS: i32 = 1;
/// The points of the pullback's lumen in the stitched mesh.
pub const MM_IV_POINTS: i32 = 2;
/// Where the vertices were that connecting the side branches removed or moved.
pub const MM_DROPPED_POINTS: i32 = 3;

/// Points of a stitch: the ring stitched at an end, in order, the lumen of the pullback, or
/// what was dropped.
#[no_mangle]
pub unsafe extern "C" fn mm_stitched_points(
    stitched: *const MmStitched,
    which: i32,
    out: *mut MmPoints,
) -> i32 {
    guard(|| {
        let stitched = &handle(stitched, "stitched")?.stitched;
        let points = match which {
            MM_PROX_BOUNDARY_POINTS => &stitched.prox_boundary_points,
            MM_DIST_BOUNDARY_POINTS => &stitched.dist_boundary_points,
            MM_IV_POINTS => &stitched.iv_points,
            MM_DROPPED_POINTS => &stitched.dropped,
            other => return invalid(format!("there are no points {other} of a stitch")),
        };
        expect_output(out, "out")?;
        put(out, MmPoints::of_vectors(points));
        Ok(())
    })
}

pub const MM_PART_CCTA: i32 = 0;
pub const MM_PART_PROX_PATCH: i32 = 1;
pub const MM_PART_DIST_PATCH: i32 = 2;
pub const MM_PART_IV_WALL: i32 = 3;

/// `stitch_parts`: one of the surfaces that were merged into the stitched mesh.
#[no_mangle]
pub unsafe extern "C" fn mm_stitched_part(
    stitched: *const MmStitched,
    part: i32,
    out: *mut MmMesh,
) -> i32 {
    guard(|| {
        let parts = &handle(stitched, "stitched")?.stitched.parts;
        let part = match part {
            MM_PART_CCTA => &parts.ccta,
            MM_PART_PROX_PATCH => &parts.prox_patch,
            MM_PART_DIST_PATCH => &parts.dist_patch,
            MM_PART_IV_WALL => &parts.iv_wall,
            other => return invalid(format!("there is no part {other} of a stitch")),
        };
        put_mesh(out, part)
    })
}

/// How many strips bridge a side branch to the wall of the pullback.
#[no_mangle]
pub unsafe extern "C" fn mm_stitched_bridge_count(
    stitched: *const MmStitched,
    out: *mut usize,
) -> i32 {
    guard(|| {
        let stitched = handle(stitched, "stitched")?;
        expect_output(out, "out")?;
        put(out, stitched.stitched.parts.bridges.len());
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn mm_stitched_bridge(
    stitched: *const MmStitched,
    index: usize,
    out: *mut MmMesh,
) -> i32 {
    guard(|| {
        let bridges = &handle(stitched, "stitched")?.stitched.parts.bridges;
        let Some(bridge) = bridges.get(index) else {
            return invalid(format!("bridge {index} of {}", bridges.len()));
        };
        put_mesh(out, bridge)
    })
}
