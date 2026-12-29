use super::SurfaceMesh;
use crate::ccta::labeled_mesh::{region, LabeledMesh, Vessel};
use crate::report::Report;
use crate::types::native::{Centerline, Contour, DiscretizedBranch, DiscretizedVesselTree};
use rayon::prelude::*;
use std::collections::BTreeMap;

/// Cuts the labelled mesh along the aorta and along every labelled branch of both coronaries,
/// each on the faces of its own label (see `SurfaceMesh::vertex_faces`), and computes the
/// reference points of the tree.
///
/// The aorta is cut from its region together with the vertices removed from the RCA and the
/// LCA, which lie on the aortic wall where a coronary runs along it. Every
/// labelled branch id must be a branch of its centerline; a branch's parent comes from
/// [`Centerline::branch_parents`]. Fails if the aorta or a main vessel (branch 0) fails. A
/// failing side branch is left out with a warning. The centerlines must be the prepared ones
/// the branches were labelled with.
pub fn discretize_vessel_tree(
    labeled: &LabeledMesh,
    ao_cl: &Centerline,
    rca_cl: &Centerline,
    lca_cl: &Centerline,
    step_size: f64,
    n_points: usize,
    report: &mut dyn Report,
) -> Result<DiscretizedVesselTree, String> {
    let labels = |vessel: Vessel| {
        labeled.branches.get(&vessel).ok_or_else(|| {
            format!(
                "results has no '{}', run label_branches_pair first",
                vessel.branches_key()
            )
        })
    };
    let (rca_labels, lca_labels) = (labels(Vessel::Rca)?, labels(Vessel::Lca)?);

    let mut aorta = labeled.region(region::AORTA).to_vec();
    for vessel in Vessel::ALL {
        aorta.extend_from_slice(labeled.region(vessel.removed_region()));
    }
    aorta.sort_unstable();
    aorta.dedup();

    let mesh = &labeled.mesh;
    let discretized_aorta =
        super::discretize_vessel_vertices(ao_cl, mesh, &aorta, 0, step_size, n_points)
            .map_err(|e| format!("aorta: {e}"))?;
    let rca = vessel_branches(
        Vessel::Rca,
        rca_cl,
        mesh,
        rca_labels,
        step_size,
        n_points,
        report,
    )?;
    let lca = vessel_branches(
        Vessel::Lca,
        lca_cl,
        mesh,
        lca_labels,
        step_size,
        n_points,
        report,
    )?;

    let tree = DiscretizedVesselTree {
        discretized_aorta,
        spacing: step_size,
        rca,
        lca,
        ao_lca: (0.0, 0.0, 0.0),
        ao_rca: (0.0, 0.0, 0.0),
        pts_cusp_rcc: None,
        pts_cusp_lcc: None,
        pts_cusp_acc: None,
        index_stj_slice: None,
        index_aa: None,
    };
    Ok(tree.calculate_ref_pts())
}

/// Discretizes every branch in `labels` (vertices by branch id). Branch 0 must succeed. A
/// failing or unlabelled side branch is left out, with a warning if it failed. Parents are set
/// from the centerline (junction contour 0 until `calculate_ref_pts`), skipping ancestors that
/// are not in the result.
fn vessel_branches(
    vessel: Vessel,
    centerline: &Centerline,
    mesh: &SurfaceMesh,
    labels: &BTreeMap<u32, Vec<usize>>,
    step_size: f64,
    n_points: usize,
    report: &mut dyn Report,
) -> Result<BTreeMap<u32, DiscretizedBranch>, String> {
    let vessel = vessel.upper();
    let known = centerline.branch_ids();
    if let Some(id) = labels.keys().find(|id| !known.contains(id)) {
        return Err(format!(
            "{vessel}: labelled branch {id} is not in the centerline (branches {known:?})"
        ));
    }
    if labels.get(&0).is_none_or(Vec::is_empty) {
        return Err(format!("{vessel} main: no vertices labelled for branch 0"));
    }

    let discretized: Vec<(u32, Result<Vec<Contour>, String>)> = labels
        .par_iter()
        .filter(|(_, vertices)| !vertices.is_empty())
        .map(|(&id, vertices)| {
            let contours = super::discretize_vessel_vertices(
                centerline, mesh, vertices, id, step_size, n_points,
            );
            (id, contours)
        })
        .collect();

    let mut branches = BTreeMap::new();
    for (id, contours) in discretized {
        match contours {
            Ok(contours) => {
                branches.insert(
                    id,
                    DiscretizedBranch {
                        contours,
                        ..Default::default()
                    },
                );
            }
            Err(e) if id == 0 => return Err(format!("{vessel} main: {e}")),
            Err(e) => report.warn(&format!("skipping {vessel} side branch {id}: {e}")),
        }
    }

    let parents = centerline.branch_parents();
    let present: Vec<u32> = branches.keys().copied().collect();
    for &id in &present {
        let parent = present_ancestor(&parents, id, |p| present.contains(&p));
        if let Some(branch) = branches.get_mut(&id) {
            branch.parent = parent.map(|p| (p, 0));
        }
    }
    Ok(branches)
}

/// Nearest ancestor of `id` in `parents` (indexed by branch id) for which `present` holds.
fn present_ancestor(
    parents: &[Option<u32>],
    id: u32,
    present: impl Fn(u32) -> bool,
) -> Option<u32> {
    let mut parent = parents.get(id as usize).copied().flatten();
    while let Some(p) = parent {
        if present(p) {
            return Some(p);
        }
        parent = parents.get(p as usize).copied().flatten();
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_present_ancestor_skips_missing_parents() {
        // 3 -> 2 -> 1 -> 0, branch 2 missing (removed or failed).
        let parents = vec![None, Some(0), Some(1), Some(2)];
        let present = |p: u32| p != 2;
        assert_eq!(present_ancestor(&parents, 3, present), Some(1));
        assert_eq!(present_ancestor(&parents, 1, present), Some(0));
        assert_eq!(present_ancestor(&parents, 0, present), None);
    }
}
