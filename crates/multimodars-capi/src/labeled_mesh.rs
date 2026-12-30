//! A mesh with the labels of its vertices: what the Python functions keep in the `results`
//! dictionary.

use crate::arrays::{put, put_mesh, string_out, surface, vertices, MmInts, MmMesh, MmMeshView};
use crate::{boxed, coronary, expect_output, guard, handle, handle_mut, invalid, release, text};
use multimodars::ccta::labeled_mesh::LabeledMesh;
use std::ffi::c_char;

/// A mesh, its named regions (`"aorta_points"`, `"rca_points"`, ...), the vertices of each
/// coronary by centerline branch, and the open rims left where vertices were removed.
pub struct MmLabeledMesh(pub(crate) LabeledMesh);

pub(crate) fn labeled_out(labeled: LabeledMesh) -> *mut MmLabeledMesh {
    boxed(MmLabeledMesh(labeled))
}

/// A copy of the caller's mesh without any label.
#[no_mangle]
pub unsafe extern "C" fn mm_labeled_mesh_new(
    mesh: *const MmMeshView,
    out: *mut *mut MmLabeledMesh,
) -> i32 {
    guard(|| {
        let mesh = surface(mesh)?;
        expect_output(out, "out")?;
        put(out, labeled_out(LabeledMesh::new(mesh)));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn mm_labeled_mesh_clone(
    labeled: *const MmLabeledMesh,
    out: *mut *mut MmLabeledMesh,
) -> i32 {
    guard(|| {
        let labeled = handle(labeled, "labeled")?;
        expect_output(out, "out")?;
        put(out, labeled_out(labeled.0.clone()));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn mm_labeled_mesh_free(labeled: *mut MmLabeledMesh) {
    release(labeled);
}

/// Sets the vertices of a region, in place of those it had. They may come in any order.
#[no_mangle]
pub unsafe extern "C" fn mm_labeled_mesh_set_region(
    labeled: *mut MmLabeledMesh,
    name: *const c_char,
    data: *const i32,
    count: usize,
) -> i32 {
    guard(|| {
        let labeled = handle_mut(labeled, "labeled")?;
        let name = text(name, "name")?;
        let region = vertices(data, count, labeled.0.mesh.vertices.len(), "the region")?;
        labeled.0.set_region(name, region);
        Ok(())
    })
}

/// Sets the vertices of one branch of a coronary (`MM_RCA` or `MM_LCA`).
#[no_mangle]
pub unsafe extern "C" fn mm_labeled_mesh_set_branch(
    labeled: *mut MmLabeledMesh,
    vessel: i32,
    branch_id: u32,
    data: *const i32,
    count: usize,
) -> i32 {
    guard(|| {
        let labeled = handle_mut(labeled, "labeled")?;
        let vessel = coronary(vessel)?;
        let mut branch = vertices(data, count, labeled.0.mesh.vertices.len(), "the branch")?;
        branch.sort_unstable();
        branch.dedup();
        labeled
            .0
            .branches
            .entry(vessel)
            .or_default()
            .insert(branch_id, branch);
        Ok(())
    })
}

/// Adds an open rim, its vertices in the order of a walk along it.
#[no_mangle]
pub unsafe extern "C" fn mm_labeled_mesh_add_rim(
    labeled: *mut MmLabeledMesh,
    data: *const i32,
    count: usize,
) -> i32 {
    guard(|| {
        let labeled = handle_mut(labeled, "labeled")?;
        let rim = vertices(data, count, labeled.0.mesh.vertices.len(), "the rim")?;
        labeled.0.rims.push(rim);
        Ok(())
    })
}

/// The mesh itself. Freed with `mm_mesh_free`.
#[no_mangle]
pub unsafe extern "C" fn mm_labeled_mesh_mesh(
    labeled: *const MmLabeledMesh,
    out: *mut MmMesh,
) -> i32 {
    guard(|| {
        let labeled = handle(labeled, "labeled")?;
        put_mesh(out, &labeled.0.mesh)
    })
}

/// How many regions the mesh has.
#[no_mangle]
pub unsafe extern "C" fn mm_labeled_mesh_region_count(
    labeled: *const MmLabeledMesh,
    out: *mut usize,
) -> i32 {
    guard(|| {
        let labeled = handle(labeled, "labeled")?;
        expect_output(out, "out")?;
        put(out, labeled.0.regions.len());
        Ok(())
    })
}

/// The name of a region, the regions being in the order of their names. Freed with
/// `mm_string_free`.
#[no_mangle]
pub unsafe extern "C" fn mm_labeled_mesh_region_name(
    labeled: *const MmLabeledMesh,
    region: usize,
    out: *mut *mut c_char,
) -> i32 {
    guard(|| {
        let labeled = handle(labeled, "labeled")?;
        expect_output(out, "out")?;
        let Some(name) = labeled.0.regions.keys().nth(region) else {
            return invalid(format!("region {region} of {}", labeled.0.regions.len()));
        };
        put(out, string_out(name));
        Ok(())
    })
}

/// The vertices of a region, ascending. None if there is no region of this name.
#[no_mangle]
pub unsafe extern "C" fn mm_labeled_mesh_region(
    labeled: *const MmLabeledMesh,
    name: *const c_char,
    out: *mut MmInts,
) -> i32 {
    guard(|| {
        let labeled = handle(labeled, "labeled")?;
        let name = text(name, "name")?;
        expect_output(out, "out")?;
        put(out, MmInts::new(labeled.0.region(name).iter().copied()));
        Ok(())
    })
}

/// Whether there is a region of this name, even one without vertices: 1 or 0.
#[no_mangle]
pub unsafe extern "C" fn mm_labeled_mesh_has_region(
    labeled: *const MmLabeledMesh,
    name: *const c_char,
    out: *mut i32,
) -> i32 {
    guard(|| {
        let labeled = handle(labeled, "labeled")?;
        let name = text(name, "name")?;
        expect_output(out, "out")?;
        put(out, i32::from(labeled.0.regions.contains_key(name)));
        Ok(())
    })
}

/// The ids of the labelled branches of a coronary, ascending.
#[no_mangle]
pub unsafe extern "C" fn mm_labeled_mesh_branch_ids(
    labeled: *const MmLabeledMesh,
    vessel: i32,
    out: *mut MmInts,
) -> i32 {
    guard(|| {
        let labeled = handle(labeled, "labeled")?;
        let vessel = coronary(vessel)?;
        expect_output(out, "out")?;
        let ids = labeled.0.branches.get(&vessel).into_iter().flatten();
        put(out, MmInts::new(ids.map(|(&id, _)| id as usize)));
        Ok(())
    })
}

/// The vertices of one branch of a coronary, ascending. None if it is not labelled.
#[no_mangle]
pub unsafe extern "C" fn mm_labeled_mesh_branch(
    labeled: *const MmLabeledMesh,
    vessel: i32,
    branch_id: u32,
    out: *mut MmInts,
) -> i32 {
    guard(|| {
        let labeled = handle(labeled, "labeled")?;
        let vessel = coronary(vessel)?;
        expect_output(out, "out")?;
        let branch = labeled
            .0
            .branches
            .get(&vessel)
            .and_then(|branches| branches.get(&branch_id));
        put(out, MmInts::new(branch.into_iter().flatten().copied()));
        Ok(())
    })
}

/// How many open rims the mesh has.
#[no_mangle]
pub unsafe extern "C" fn mm_labeled_mesh_rim_count(
    labeled: *const MmLabeledMesh,
    out: *mut usize,
) -> i32 {
    guard(|| {
        let labeled = handle(labeled, "labeled")?;
        expect_output(out, "out")?;
        put(out, labeled.0.rims.len());
        Ok(())
    })
}

/// The vertices of a rim in the order of a walk along it.
#[no_mangle]
pub unsafe extern "C" fn mm_labeled_mesh_rim(
    labeled: *const MmLabeledMesh,
    rim: usize,
    out: *mut MmInts,
) -> i32 {
    guard(|| {
        let labeled = handle(labeled, "labeled")?;
        expect_output(out, "out")?;
        let Some(vertices) = labeled.0.rims.get(rim) else {
            return invalid(format!("rim {rim} of {}", labeled.0.rims.len()));
        };
        put(out, MmInts::new(vertices.iter().copied()));
        Ok(())
    })
}
