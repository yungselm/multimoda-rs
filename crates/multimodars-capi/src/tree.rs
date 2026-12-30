//! The discretized vessel tree: the cross sections of the aorta and of every branch of the
//! coronaries, and the reference points a pullback is placed by.

use crate::arrays::{put, vectors, MmInts, MmPoints};
use crate::centerline::MmCenterline;
use crate::labeled_mesh::MmLabeledMesh;
use crate::{
    boxed, coronary, expect_output, guard, handle, handle_mut, index, invalid, release,
    tree_vessel, Failure, Messages,
};
use multimodars::ccta::discretizing::vessel_tree;
use multimodars::ccta::labeled_mesh::Vessel;
use multimodars::ccta::regions::TreeVessel;
use multimodars::ccta::scaling;
use multimodars::types::native::{
    Contour, DiscretizedBranch, DiscretizedVesselTree, ReferenceTriplet,
};
use std::collections::BTreeMap;

pub struct MmVesselTree(pub(crate) DiscretizedVesselTree);

fn branches(tree: &DiscretizedVesselTree, vessel: Vessel) -> &BTreeMap<u32, DiscretizedBranch> {
    match vessel {
        Vessel::Rca => &tree.rca,
        Vessel::Lca => &tree.lca,
    }
}

fn branch(
    tree: &DiscretizedVesselTree,
    vessel: Vessel,
    branch_id: u32,
) -> Result<&DiscretizedBranch, Failure> {
    match branches(tree, vessel).get(&branch_id) {
        Some(branch) => Ok(branch),
        None => invalid(format!(
            "the tree has no branch {branch_id} of the {}",
            vessel.upper()
        )),
    }
}

/// `discretize_vessel_tree`: cuts the labelled mesh into cross sections every `step_size` mm
/// along the centerlines, `n_points` points each, and finds the reference points. The mesh
/// needs its branch labels (see `mm_label_branches`).
#[no_mangle]
pub unsafe extern "C" fn mm_discretize_vessel_tree(
    ao_cl: *const MmCenterline,
    rca_cl: *const MmCenterline,
    lca_cl: *const MmCenterline,
    labeled: *const MmLabeledMesh,
    step_size: f64,
    n_points: i64,
    out: *mut *mut MmVesselTree,
) -> i32 {
    guard(|| {
        let ao_cl = handle(ao_cl, "ao_cl")?;
        let rca_cl = handle(rca_cl, "rca_cl")?;
        let lca_cl = handle(lca_cl, "lca_cl")?;
        let labeled = handle(labeled, "labeled")?;
        let n_points = index(n_points, "n_points")?;
        expect_output(out, "out")?;
        let tree = vessel_tree::discretize_vessel_tree(
            &labeled.0,
            &ao_cl.0,
            &rca_cl.0,
            &lca_cl.0,
            step_size,
            n_points,
            &mut Messages,
        )?;
        put(out, boxed(MmVesselTree(tree)));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn mm_vessel_tree_clone(
    tree: *const MmVesselTree,
    out: *mut *mut MmVesselTree,
) -> i32 {
    guard(|| {
        let tree = handle(tree, "tree")?;
        expect_output(out, "out")?;
        put(out, boxed(MmVesselTree(tree.0.clone())));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn mm_vessel_tree_free(tree: *mut MmVesselTree) {
    release(tree);
}

/// Takes a branch of a coronary out of the tree, in place: `del tree.rca[branch_id]` in
/// Python. A branch the tree does not have is nothing to take out. The reference points are
/// those of before until `mm_vessel_tree_calculate_ref_pts` is called.
#[no_mangle]
pub unsafe extern "C" fn mm_vessel_tree_remove_branch(
    tree: *mut MmVesselTree,
    vessel: i32,
    branch_id: u32,
) -> i32 {
    guard(|| {
        let tree = handle_mut(tree, "tree")?;
        match coronary(vessel)? {
            Vessel::Rca => tree.0.rca.remove(&branch_id),
            Vessel::Lca => tree.0.lca.remove(&branch_id),
        };
        Ok(())
    })
}

/// `DiscretizedVesselTree.calculate_ref_pts`: computes the reference points anew, in place.
#[no_mangle]
pub unsafe extern "C" fn mm_vessel_tree_calculate_ref_pts(tree: *mut MmVesselTree) -> i32 {
    guard(|| {
        let tree = handle_mut(tree, "tree")?;
        tree.0 = tree.0.clone().calculate_ref_pts();
        Ok(())
    })
}

/// `sync_tree_to_mesh`: moves the cross sections along with the mesh they were cut from, in
/// place. `old_vertices` is that mesh and `new_vertices` the same vertices where they are
/// now, `vertex_count` of each. In Python `k` is 4.
#[no_mangle]
pub unsafe extern "C" fn mm_sync_tree_to_mesh(
    tree: *mut MmVesselTree,
    old_vertices: *const f64,
    new_vertices: *const f64,
    vertex_count: usize,
    k: i64,
) -> i32 {
    guard(|| {
        let tree = handle_mut(tree, "tree")?;
        let old = vectors(old_vertices, vertex_count, "old_vertices")?;
        let new = vectors(new_vertices, vertex_count, "new_vertices")?;
        let k = index(k, "k")?;
        let mut moved = tree.0.clone();
        if scaling::sync_tree_to_mesh(&mut moved, &old, &new, k)? {
            tree.0 = moved;
        }
        Ok(())
    })
}

/// The ids of the branches of a vessel, ascending. The aorta has one, 0, if it has slices.
#[no_mangle]
pub unsafe extern "C" fn mm_vessel_tree_branch_ids(
    tree: *const MmVesselTree,
    vessel: i32,
    out: *mut MmInts,
) -> i32 {
    guard(|| {
        let tree = handle(tree, "tree")?;
        let vessel = tree_vessel(vessel)?;
        expect_output(out, "out")?;
        let ids: Vec<usize> = match vessel {
            TreeVessel::Aorta if tree.0.discretized_aorta.is_empty() => Vec::new(),
            TreeVessel::Aorta => vec![0],
            TreeVessel::Coronary(vessel) => branches(&tree.0, vessel)
                .keys()
                .map(|&id| id as usize)
                .collect(),
        };
        put(out, MmInts::new(ids));
        Ok(())
    })
}

/// The cross sections of the aorta or of one branch of a coronary, from proximal to distal:
/// the points of all of them one after the other in `out_points`, how many each has in
/// `out_counts`, and the centerline point each was cut at in `out_centres`.
#[no_mangle]
pub unsafe extern "C" fn mm_vessel_tree_slices(
    tree: *const MmVesselTree,
    vessel: i32,
    branch_id: u32,
    out_points: *mut MmPoints,
    out_counts: *mut MmInts,
    out_centres: *mut MmPoints,
) -> i32 {
    guard(|| {
        let tree = handle(tree, "tree")?;
        let contours: &[Contour] = match tree_vessel(vessel)? {
            TreeVessel::Aorta => &tree.0.discretized_aorta,
            TreeVessel::Coronary(vessel) => &branch(&tree.0, vessel, branch_id)?.contours,
        };
        expect_output(out_points, "out_points")?;
        expect_output(out_counts, "out_counts")?;
        expect_output(out_centres, "out_centres")?;
        let points = contours
            .iter()
            .flat_map(|contour| contour.points.iter().map(|p| [p.x, p.y, p.z]));
        put(out_points, MmPoints::new(points));
        put(
            out_counts,
            MmInts::new(contours.iter().map(|contour| contour.points.len())),
        );
        let centres = contours.iter().map(|contour| {
            let (x, y, z) = contour.centroid.unwrap_or((0.0, 0.0, 0.0));
            [x, y, z]
        });
        put(out_centres, MmPoints::new(centres));
        Ok(())
    })
}

/// Three points that place a pullback: `main_ref` lies towards the vessel the branch
/// leaves, the others a quarter of the ring to either side, seen from proximal to distal.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MmReferenceTriplet {
    pub main_ref: [f64; 3],
    pub counter_clock_ref: [f64; 3],
    pub clock_ref: [f64; 3],
}

fn triplet(triplet: &ReferenceTriplet) -> MmReferenceTriplet {
    let point = |(x, y, z): (f64, f64, f64)| [x, y, z];
    MmReferenceTriplet {
        main_ref: point(triplet.main_ref),
        counter_clock_ref: point(triplet.counter_clock_ref),
        clock_ref: point(triplet.clock_ref),
    }
}

/// Where a branch of a coronary sits in the tree.
#[repr(C)]
pub struct MmTreeBranch {
    /// 1 if the branch leaves another branch, 0 for the main vessel.
    pub has_parent: i32,
    pub parent_branch: u32,
    /// The slice of the parent nearest the start of this branch.
    pub parent_slice: usize,
    /// 1 if `ostium` is set: the reference points at the start of the branch.
    pub has_ostium: i32,
    pub ostium: MmReferenceTriplet,
    /// How many branches leave this one.
    pub bifurcation_count: usize,
}

#[no_mangle]
pub unsafe extern "C" fn mm_vessel_tree_branch(
    tree: *const MmVesselTree,
    vessel: i32,
    branch_id: u32,
    out: *mut MmTreeBranch,
) -> i32 {
    guard(|| {
        let tree = handle(tree, "tree")?;
        let branch = branch(&tree.0, coronary(vessel)?, branch_id)?;
        expect_output(out, "out")?;
        let (parent_branch, parent_slice) = branch.parent.unwrap_or((0, 0));
        put(
            out,
            MmTreeBranch {
                has_parent: i32::from(branch.parent.is_some()),
                parent_branch,
                parent_slice,
                has_ostium: i32::from(branch.ostium.is_some()),
                ostium: branch.ostium.as_ref().map(triplet).unwrap_or_default(),
                bifurcation_count: branch.bifurcations.len(),
            },
        );
        Ok(())
    })
}

/// The reference points on a branch where the `index`-th of its child branches leaves it,
/// the children being in the order of their ids, and the id of that child.
#[no_mangle]
pub unsafe extern "C" fn mm_vessel_tree_bifurcation(
    tree: *const MmVesselTree,
    vessel: i32,
    branch_id: u32,
    index: usize,
    out_child: *mut u32,
    out: *mut MmReferenceTriplet,
) -> i32 {
    guard(|| {
        let tree = handle(tree, "tree")?;
        let branch = branch(&tree.0, coronary(vessel)?, branch_id)?;
        expect_output(out_child, "out_child")?;
        expect_output(out, "out")?;
        let Some((&child, at)) = branch.bifurcations.iter().nth(index) else {
            return invalid(format!(
                "bifurcation {index} of {}",
                branch.bifurcations.len()
            ));
        };
        put(out_child, child);
        put(out, triplet(at));
        Ok(())
    })
}
