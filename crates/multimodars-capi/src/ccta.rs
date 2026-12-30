//! Labelling the CCTA mesh, changing which part of it there is, scaling it and remeshing.

use crate::arrays::{put, put_mesh, surface, vectors, vertices, MmMesh, MmMeshView, MmPoints};
use crate::centerline::{centerline_out, MmCenterline};
use crate::labeled_mesh::{labeled_out, MmLabeledMesh};
use crate::pullback::MmGeometry;
use crate::tree::MmVesselTree;
use crate::{
    coronary_or_any, expect_output, failed, guard, handle, handle_mut, index, invalid, slice, text,
    tree_vessel, Messages,
};
use multimodars::ccta::discretizing::cutting::Keep;
use multimodars::ccta::labeled_mesh::region;
use multimodars::ccta::labeling::{self, CoronarySettings, LabelSettings};
use multimodars::ccta::regions::{self, TreeVessel};
use multimodars::ccta::{postprocessing, scaling};
use std::collections::BTreeMap;
use std::ffi::c_char;

// ---------------------------------------------------------------------------
// Labelling
// ---------------------------------------------------------------------------

/// How [`mm_label_geometry`] finds the vessels on the mesh.
#[repr(C)]
pub struct MmLabelSettings {
    /// Whether the coronary leaves the aorta at an acute angle, 1 or 0.
    pub acute_takeoff_rca: i32,
    pub acute_takeoff_lca: i32,
    pub range_mm_takeoff_rca: f64,
    pub range_mm_takeoff_lca: f64,
    pub step_size_mm: f64,
    pub bounding_sphere_radius_mm_rca: f64,
    pub bounding_sphere_radius_mm_lca: f64,
    pub tolerance_float: f64,
}

const DEFAULT_LABEL_SETTINGS: MmLabelSettings = MmLabelSettings {
    acute_takeoff_rca: 0,
    acute_takeoff_lca: 0,
    range_mm_takeoff_rca: 60.0,
    range_mm_takeoff_lca: 60.0,
    step_size_mm: 1.0,
    bounding_sphere_radius_mm_rca: 3.0,
    bounding_sphere_radius_mm_lca: 3.0,
    tolerance_float: 1e-6,
};

/// The settings `label_geometry` has in Python when none are given.
#[no_mangle]
pub unsafe extern "C" fn mm_label_settings_init(settings: *mut MmLabelSettings) {
    if !settings.is_null() {
        put(settings, DEFAULT_LABEL_SETTINGS);
    }
}

/// `label_geometry`: labels the aorta and the two coronaries on the mesh. The centerlines
/// are prepared ones (see `mm_prepare_centerline`). `settings` may be null.
#[no_mangle]
pub unsafe extern "C" fn mm_label_geometry(
    mesh: *const MmMeshView,
    centerline_aorta: *const MmCenterline,
    centerline_rca: *const MmCenterline,
    centerline_lca: *const MmCenterline,
    settings: *const MmLabelSettings,
    out: *mut *mut MmLabeledMesh,
) -> i32 {
    guard(|| {
        let mesh = surface(mesh)?;
        let aorta = handle(centerline_aorta, "centerline_aorta")?;
        let rca = handle(centerline_rca, "centerline_rca")?;
        let lca = handle(centerline_lca, "centerline_lca")?;
        expect_output(out, "out")?;
        let given = settings.as_ref().unwrap_or(&DEFAULT_LABEL_SETTINGS);
        let settings = LabelSettings {
            rca: CoronarySettings {
                sphere_radius_mm: given.bounding_sphere_radius_mm_rca,
                acute_takeoff: given.acute_takeoff_rca != 0,
                takeoff_range_mm: given.range_mm_takeoff_rca,
            },
            lca: CoronarySettings {
                sphere_radius_mm: given.bounding_sphere_radius_mm_lca,
                acute_takeoff: given.acute_takeoff_lca != 0,
                takeoff_range_mm: given.range_mm_takeoff_lca,
            },
            step_size_mm: given.step_size_mm,
            tolerance: given.tolerance_float,
        };
        let mut messages = Messages;
        labeling::provided_ccta_mesh(&mesh, &mut messages);
        let labeled =
            labeling::label_geometry(mesh, &aorta.0, &rca.0, &lca.0, &settings, &mut messages)?;
        put(out, labeled_out(labeled));
        Ok(())
    })
}

/// `label_branches`: gives every vertex of a coronary the branch of `centerline` it belongs
/// to, in place. `vessel` is `MM_RCA` or `MM_LCA`, or `MM_ANY_VESSEL` to find the coronary
/// the centerline runs through.
#[no_mangle]
pub unsafe extern "C" fn mm_label_branches(
    centerline: *const MmCenterline,
    labeled: *mut MmLabeledMesh,
    vessel: i32,
    bounding_sphere_radius_mm: f64,
) -> i32 {
    guard(|| {
        let centerline = handle(centerline, "centerline")?;
        let labeled = handle_mut(labeled, "labeled")?;
        let vessel = coronary_or_any(vessel)?;
        if let Some(vessel) = vessel {
            if !labeled.0.regions.contains_key(vessel.points_region()) {
                return failed(format!("there is no label '{}'", vessel.points_region()));
            }
        }
        // Nothing is changed if it fails.
        let mut changed = labeled.0.clone();
        labeling::label_branches(
            &mut changed,
            &centerline.0,
            vessel,
            bounding_sphere_radius_mm,
            &mut Messages,
        )?;
        labeled.0 = changed;
        Ok(())
    })
}

/// `label_anomalous_region`: splits the vessel along branch `branch_id` of `centerline`
/// into what lies before, in and after the aligned pullback `frames`, in place. The
/// vessel's other vertices become `"off_path_points"`.
#[no_mangle]
pub unsafe extern "C" fn mm_label_anomalous_region(
    centerline: *const MmCenterline,
    frames: *const MmGeometry,
    labeled: *mut MmLabeledMesh,
    branch_id: u32,
) -> i32 {
    guard(|| {
        let centerline = handle(centerline, "centerline")?;
        let frames = handle(frames, "frames")?;
        let labeled = handle_mut(labeled, "labeled")?;
        let mut changed = labeled.0.clone();
        labeling::label_anomalous_region(
            &mut changed,
            &centerline.0,
            &frames.0.frames,
            branch_id,
            &mut Messages,
        )?;
        labeled.0 = changed;
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Regions
// ---------------------------------------------------------------------------

/// `remove_labeled_points_from_mesh`: the mesh without the vertices of the named regions,
/// with its labels and the rims of the openings. `target_boundaries` is the number of rims
/// the removal is to leave (2 before a stitch), 0 or less for whatever it leaves. If the
/// regions hold no vertex the result is a copy.
#[no_mangle]
pub unsafe extern "C" fn mm_remove_labeled_points_from_mesh(
    labeled: *const MmLabeledMesh,
    region_keys: *const *const c_char,
    region_key_count: usize,
    target_boundaries: i32,
    out: *mut *mut MmLabeledMesh,
) -> i32 {
    guard(|| {
        let labeled = handle(labeled, "labeled")?;
        let keys = slice(region_keys, region_key_count, "region_keys")?
            .iter()
            .map(|&key| text(key, "a region key"))
            .collect::<Result<Vec<&str>, _>>()?;
        expect_output(out, "out")?;
        let target = usize::try_from(target_boundaries).ok().filter(|&n| n > 0);
        let trimmed = regions::remove_regions(&labeled.0, &keys, target, &mut Messages);
        put(
            out,
            labeled_out(trimmed.unwrap_or_else(|| labeled.0.clone())),
        );
        Ok(())
    })
}

/// `remove_branch`: the mesh and the centerline without a side branch and everything that
/// grows out of it. With `fill_hole` the opening it leaves is closed. The other branches
/// keep their ids.
#[no_mangle]
pub unsafe extern "C" fn mm_remove_branch(
    labeled: *const MmLabeledMesh,
    centerline: *const MmCenterline,
    branch_id: u32,
    fill_hole: i32,
    out: *mut *mut MmLabeledMesh,
    out_centerline: *mut *mut MmCenterline,
) -> i32 {
    guard(|| {
        let labeled = handle(labeled, "labeled")?;
        let centerline = handle(centerline, "centerline")?;
        expect_output(out, "out")?;
        expect_output(out_centerline, "out_centerline")?;
        let (trimmed, shortened) = regions::remove_branch(
            &labeled.0,
            &centerline.0,
            branch_id,
            fill_hole != 0,
            &mut Messages,
        )?;
        put(out, labeled_out(trimmed));
        put(out_centerline, centerline_out(shortened));
        Ok(())
    })
}

/// Which side of a cut stays.
pub const MM_KEEP_LARGER: i32 = 0;
pub const MM_KEEP_PROXIMAL: i32 = 1;
pub const MM_KEEP_DISTAL: i32 = 2;

/// `cut_at_slice`: cuts the mesh and the centerline of a vessel at the plane of a slice of
/// the tree and closes the cut with a flat cap. The mesh needs no labels. `slice_idx`
/// counts from the distal end when negative, `branch_id` is not used for the aorta. In
/// Python `search_radius_factor` is 2.0 and `snap_fraction` 0.2.
///
/// `out_cap` is the cap as a mesh of its own, facing away from the kept mesh.
#[no_mangle]
pub unsafe extern "C" fn mm_cut_at_slice(
    labeled: *const MmLabeledMesh,
    tree: *const MmVesselTree,
    centerline: *const MmCenterline,
    vessel: i32,
    slice_idx: i64,
    branch_id: u32,
    keep: i32,
    search_radius_factor: f64,
    snap_fraction: f64,
    out: *mut *mut MmLabeledMesh,
    out_centerline: *mut *mut MmCenterline,
    out_cap: *mut MmMesh,
) -> i32 {
    guard(|| {
        let labeled = handle(labeled, "labeled")?;
        let tree = handle(tree, "tree")?;
        let centerline = handle(centerline, "centerline")?;
        let vessel = tree_vessel(vessel)?;
        let branch_id = match vessel {
            TreeVessel::Aorta => 0,
            TreeVessel::Coronary(_) => branch_id,
        };
        let keep = match keep {
            MM_KEEP_LARGER => Keep::Larger,
            MM_KEEP_PROXIMAL => Keep::Proximal,
            MM_KEEP_DISTAL => Keep::Distal,
            other => {
                return invalid(format!(
                    "keep must be MM_KEEP_LARGER, MM_KEEP_PROXIMAL or MM_KEEP_DISTAL, got {other}"
                ))
            }
        };
        let Ok(slice_idx) = isize::try_from(slice_idx) else {
            return invalid(format!("slice_idx {slice_idx} is no index"));
        };
        expect_output(out, "out")?;
        expect_output(out_centerline, "out_centerline")?;
        expect_output(out_cap, "out_cap")?;
        let cut = regions::cut_at_slice(
            &labeled.0,
            &tree.0,
            &centerline.0,
            vessel,
            slice_idx,
            branch_id,
            keep,
            search_radius_factor,
            snap_fraction,
            &mut Messages,
        );
        let cut = match cut {
            Ok(cut) => cut,
            Err(error) => return failed(error),
        };
        put_mesh(out_cap, &cut.cap)?;
        put(out, labeled_out(cut.labeled));
        put(out_centerline, centerline_out(cut.centerline));
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Scaling
// ---------------------------------------------------------------------------

/// The vertices of one branch, for [`mm_scale_region_centerline_morphing`].
#[repr(C)]
pub struct MmBranchVertices {
    pub branch_id: u32,
    pub vertices: *const i32,
    pub count: usize,
}

/// `scale_region_centerline_morphing`: where the vertices of a mesh are after those of
/// `region` moved `radius_adjustment_mm` away from the centerline (towards it if negative).
/// With `branches`, each of them moves around its own branch. `out` holds all vertices of
/// the mesh, in their order.
#[no_mangle]
pub unsafe extern "C" fn mm_scale_region_centerline_morphing(
    mesh_vertices: *const f64,
    vertex_count: usize,
    region: *const i32,
    region_count: usize,
    centerline: *const MmCenterline,
    radius_adjustment_mm: f64,
    branches: *const MmBranchVertices,
    branch_count: usize,
    out: *mut MmPoints,
) -> i32 {
    guard(|| {
        let mesh_vertices = vectors(mesh_vertices, vertex_count, "mesh_vertices")?;
        let region = {
            let mut region = vertices(region, region_count, vertex_count, "region")?;
            region.sort_unstable();
            region.dedup();
            region
        };
        let centerline = handle(centerline, "centerline")?;
        let mut by_branch = BTreeMap::new();
        for branch in slice(branches, branch_count, "branches")? {
            let mut of_branch = vertices(branch.vertices, branch.count, vertex_count, "a branch")?;
            of_branch.sort_unstable();
            of_branch.dedup();
            by_branch.insert(branch.branch_id, of_branch);
        }
        expect_output(out, "out")?;
        let scaled = scaling::scale_region_centerline_morphing(
            &mesh_vertices,
            &region,
            &centerline.0,
            radius_adjustment_mm,
            Some(&by_branch),
            &mut Messages,
        )?;
        put(out, MmPoints::of_vectors(&scaled));
        Ok(())
    })
}

/// `find_distal_and_proximal_scaling`: by how many mm the radius of the vessel differs from
/// the pullback's just before and just after it. The mesh needs the pullback region
/// (`"anomalous_points"`). In Python `dist_range` is 3 and `prox_range` 2.
#[no_mangle]
pub unsafe extern "C" fn mm_find_distal_and_proximal_scaling(
    frames: *const MmGeometry,
    centerline: *const MmCenterline,
    labeled: *const MmLabeledMesh,
    dist_range: i64,
    prox_range: i64,
    out_proximal: *mut f64,
    out_distal: *mut f64,
) -> i32 {
    guard(|| {
        let frames = handle(frames, "frames")?;
        let centerline = handle(centerline, "centerline")?;
        let labeled = handle(labeled, "labeled")?;
        let dist_range = index(dist_range, "dist_range")?;
        let prox_range = index(prox_range, "prox_range")?;
        expect_output(out_proximal, "out_proximal")?;
        expect_output(out_distal, "out_distal")?;
        let Some(pullback) = labeled.0.regions.get(region::ANOMALOUS) else {
            return failed(format!("there is no label '{}'", region::ANOMALOUS));
        };
        let (proximal, distal) = scaling::find_distal_and_proximal_scaling(
            &frames.0.frames,
            &centerline.0,
            &labeled.0.coords(pullback),
            dist_range,
            prox_range,
            &mut Messages,
        )?;
        put(out_proximal, proximal);
        put(out_distal, distal);
        Ok(())
    })
}

/// `find_aorta_scaling`: by how many mm the aortic wall has to move to meet the wall of the
/// pullback, from the vertices the labelling took out of the aorta behind a coronary with
/// an acute takeoff. `vessel` names that coronary; with `MM_ANY_VESSEL` it is the one that
/// has such vertices, and it is an error if both have.
#[no_mangle]
pub unsafe extern "C" fn mm_find_aorta_scaling(
    frames: *const MmGeometry,
    cl_aorta: *const MmCenterline,
    labeled: *const MmLabeledMesh,
    vessel: i32,
    out: *mut f64,
) -> i32 {
    guard(|| {
        let frames = handle(frames, "frames")?;
        let cl_aorta = handle(cl_aorta, "cl_aorta")?;
        let labeled = handle(labeled, "labeled")?;
        let vessel = coronary_or_any(vessel)?;
        expect_output(out, "out")?;
        let removed = |vessel: multimodars::ccta::labeled_mesh::Vessel| {
            labeled.0.regions.get(vessel.removed_region())
        };
        let vessel =
            match scaling::vessel_of_removed_points(vessel, |vessel| removed(vessel).map(Vec::len))
            {
                Ok(vessel) => vessel,
                Err(error) => return failed(error),
            };
        let intramural = removed(vessel).map_or_else(Vec::new, |points| labeled.0.coords(points));
        let found =
            scaling::find_aorta_scaling(&frames.0.frames, &cl_aorta.0, &intramural, &mut Messages)?;
        put(out, found);
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// The stitched mesh afterwards
// ---------------------------------------------------------------------------

/// `fix_and_remesh_stitched_mesh`: repairs the mesh and remeshes it to triangles of one
/// size. `target_edge_length_mm` 0 or less takes the 25th percentile of the edge lengths of
/// the mesh. What it does goes to the message handler (`verbose=True` in Python).
#[no_mangle]
pub unsafe extern "C" fn mm_fix_and_remesh_stitched_mesh(
    mesh: *const MmMeshView,
    target_edge_length_mm: f64,
    remesh_iterations: i64,
    out: *mut MmMesh,
) -> i32 {
    guard(|| {
        let mesh = surface(mesh)?;
        let iterations = index(remesh_iterations, "remesh_iterations")?;
        expect_output(out, "out")?;
        let target = (target_edge_length_mm > 0.0).then_some(target_edge_length_mm);
        let remeshed =
            postprocessing::fix_and_remesh_stitched_mesh(&mesh, target, iterations, &mut Messages)?;
        put_mesh(out, &remeshed)
    })
}
