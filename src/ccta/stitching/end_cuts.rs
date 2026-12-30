//! Clean rims for the stitch, cut at slices of the discretized tree.
//!
//! Removing a segment from the CCTA mesh leaves a jagged rim at each end of the opening,
//! along the triangles the labels happened to cover. Away from the ostium, [`cut_clean_ends`]
//! replaces such a rim by a planar cut at one of the vessel's contours in the discretized
//! tree (the same cut as an outlet in [`crate::ccta::regions::cut_at_slice`], left open), so
//! the rim the intravascular end frame is joined to is round and flat like the frame itself.
//! Everything between the old rim and the plane is removed.

use super::boundary::{
    assign_rings_to_ends, proximal_ring_message, ring_is_ostium, OSTIUM_MIN_FRACTION,
};
use super::helpers::{mean, Point};
use crate::ccta::discretizing::cutting::{CutPlane, Keep};
use crate::ccta::labeled_mesh::{region, LabeledMesh, Vessel};
use crate::ccta::regions::cut_labeled_mesh;
use crate::report::Report;
use crate::types::native::{Contour, DiscretizedVesselTree};
use std::collections::BTreeMap;

/// An end of the opening the removal left, and of the intravascular segment that fills it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum End {
    Proximal,
    Distal,
}

impl End {
    /// `"proximal"` or `"distal"`.
    pub fn name(self) -> &'static str {
        match self {
            End::Proximal => "proximal",
            End::Distal => "distal",
        }
    }

    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "proximal" => Ok(End::Proximal),
            "distal" => Ok(End::Distal),
            other => Err(format!("end must be 'proximal' or 'distal', got {other:?}")),
        }
    }

    /// The side of a cut that stays: the one away from the opening.
    fn keep(self) -> Keep {
        match self {
            End::Proximal => Keep::Proximal,
            End::Distal => Keep::Distal,
        }
    }
}

/// A mesh with its ends cut clean by [`cut_clean_ends`].
#[derive(Debug, Clone, PartialEq)]
pub struct CleanEnds {
    /// The cut mesh with its labels, the cut rims in place of the old ones.
    pub labeled: LabeledMesh,
    /// The contour each end was cut at.
    pub used: BTreeMap<End, usize>,
    /// Whether the proximal rim is the ostium.
    pub proximal_is_ostium: bool,
}

/// Points of the vertices `ring` of the mesh.
fn points_of(labeled: &LabeledMesh, ring: &[usize]) -> Vec<Point> {
    ring.iter().map(|&v| labeled.mesh.vertices[v]).collect()
}

/// Replace the distal rim, and the proximal one unless it is the ostium, by a planar cut at
/// a contour of the vessel each rim lies on.
///
/// The vessel (and branch) of a rim is the one most of its vertices are labelled with. A
/// rim's contour is `distal_cut_slice` / `proximal_cut_slice` (an index into that branch's
/// contours), or by default the contour nearest the opening that has the whole rim on the
/// opening's side: the first one distal of the distal rim, the last one proximal of the
/// proximal rim. The contour used is reported.
///
/// The rims are those of `labeled`; which of them is at which end follows from
/// `prox_centroid` and `dist_centroid`, the centroids of the end frames of the intravascular
/// segment. `proximal_is_ostium` `None` decides by the proximal rim itself and says so. With
/// fewer than two rims nothing is cut (the stitch reports that itself).
///
/// Fails if a rim's vertices carry no branch label, no contour has the whole rim on the
/// opening's side, the cut fails, or it leaves part of the old rim behind. The message names
/// the argument to choose another contour with.
#[allow(clippy::too_many_arguments)]
pub fn cut_clean_ends(
    labeled: &LabeledMesh,
    tree: &DiscretizedVesselTree,
    prox_centroid: &Point,
    dist_centroid: &Point,
    proximal_is_ostium: Option<bool>,
    proximal_cut_slice: Option<i64>,
    distal_cut_slice: Option<i64>,
    report: &mut dyn Report,
) -> Result<CleanEnds, String> {
    // Rims that are empty are no rings, but keep their place.
    let rims: Vec<usize> = (0..labeled.rims.len())
        .filter(|&k| !labeled.rims[k].is_empty())
        .collect();
    let rings: Vec<Vec<Point>> = rims
        .iter()
        .map(|&k| points_of(labeled, &labeled.rims[k]))
        .collect();
    let Some((prox, dist, _)) = assign_rings_to_ends(&rings, prox_centroid, dist_centroid) else {
        return Ok(CleanEnds {
            labeled: labeled.clone(),
            used: BTreeMap::new(),
            proximal_is_ostium: proximal_is_ostium.unwrap_or(false),
        });
    };
    let proximal_is_ostium = proximal_is_ostium.unwrap_or_else(|| {
        let aorta = points_of(labeled, labeled.region(region::AORTA));
        let is_ostium = ring_is_ostium(&rings[prox], &aorta, OSTIUM_MIN_FRACTION);
        report.info(proximal_ring_message(is_ostium));
        is_ostium
    });

    let mut ends = vec![(End::Distal, rims[dist], distal_cut_slice)];
    if !proximal_is_ostium {
        ends.push((End::Proximal, rims[prox], proximal_cut_slice));
    }
    let mut labeled = labeled.clone();
    let mut used = BTreeMap::new();
    for (end, rim, slice_idx) in ends {
        let (cut, slice) = cut_end(&labeled, tree, end, rim, slice_idx, report)?;
        labeled = cut;
        used.insert(end, slice);
    }
    Ok(CleanEnds {
        labeled,
        used,
        proximal_is_ostium,
    })
}

/// The contours of a branch of the tree.
fn contours_of(
    tree: &DiscretizedVesselTree,
    vessel: Vessel,
    branch_id: u32,
) -> Result<&[Contour], String> {
    let branches = match vessel {
        Vessel::Rca => &tree.rca,
        Vessel::Lca => &tree.lca,
    };
    branches
        .get(&branch_id)
        .map(|branch| branch.contours.as_slice())
        .ok_or_else(|| {
            format!(
                "the discretized tree has no {} branch {branch_id}",
                vessel.upper()
            )
        })
}

/// `(vessel, branch id, default contour)` the rim `ring` at the `end` of the opening is cut
/// on. The default is `None` when no contour has the whole rim on the opening's side.
pub fn end_target(
    labeled: &LabeledMesh,
    tree: &DiscretizedVesselTree,
    end: End,
    ring: &[usize],
) -> Result<(Vessel, u32, Option<usize>), String> {
    let (vessel, branch_id) = branch_of_ring(ring, labeled)?;
    let contours = contours_of(tree, vessel, branch_id)?;
    let default = nearest_clear_contour(contours, &points_of(labeled, ring), end);
    Ok((vessel, branch_id, default))
}

/// The mesh with the rim `rim` at the `end` of the opening cut away at a contour, the open
/// cut rim stored in its place, and that contour.
fn cut_end(
    labeled: &LabeledMesh,
    tree: &DiscretizedVesselTree,
    end: End,
    rim: usize,
    slice_idx: Option<i64>,
    report: &mut dyn Report,
) -> Result<(LabeledMesh, usize), String> {
    let end_name = end.name();
    let arg = format!("{end_name}_cut_slice");
    let (vessel, branch_id, default) = end_target(labeled, tree, end, &labeled.rims[rim])?;
    let name = format!("{} branch {branch_id}", vessel.upper());
    let contours = contours_of(tree, vessel, branch_id)?;
    let (slice, how) = match slice_idx {
        None => {
            let slice = default.ok_or_else(|| {
                format!(
                    "no contour of {name} has the whole {end_name} rim on the opening's \
                     side; choose one with {arg}"
                )
            })?;
            (
                slice,
                "nearest the opening with the whole rim on its side".to_string(),
            )
        }
        Some(chosen) => {
            let slice = usize::try_from(chosen)
                .ok()
                .filter(|&k| k < contours.len())
                .ok_or_else(|| {
                    format!(
                        "{arg}={chosen} is out of range ({name} has {} contours)",
                        contours.len()
                    )
                })?;
            (slice, format!("from {arg}"))
        }
    };

    // The side of the plane away from the opening stays.
    let before = branch_sizes(labeled);
    let cut = CutPlane::from_contour(&contours[slice])
        .and_then(|plane| cut_labeled_mesh(labeled, &plane, end.keep(), 2.0, 0.2, false))
        .map_err(|err| {
            format!(
                "cutting the {end_name} end at {name} contour {slice} failed ({err}); \
                 choose another contour with {arg}"
            )
        })?;
    let mut updated = cut.labeled;
    if !updated.rims[rim].is_empty() {
        return Err(format!(
            "the cut at {name} contour {slice} leaves {} points of the old {end_name} rim \
             behind; choose a contour further from the opening with {arg}",
            updated.rims[rim].len()
        ));
    }
    updated.rims[rim] = cut.ring;

    let after = branch_sizes(&updated);
    for (&(v, b), &n) in &before {
        let left = after.get(&(v, b)).copied().unwrap_or(0);
        if (v, b) != (vessel, branch_id) && left < n {
            report.info(&format!(
                "Warning: the {end_name} cut also removed {} vertices of {} branch {b}, \
                 which leaves the stretch between the old rim and the plane; choose a \
                 contour nearer the opening with {arg} to keep it",
                n - left,
                v.upper()
            ));
        }
    }
    report.info(&format!(
        "Cut the {end_name} end at {name} contour {slice} ({how}): open rim of {} points",
        updated.rims[rim].len()
    ));
    Ok((updated, slice))
}

/// `(vessel, branch id)` most of the vertices `ring` are labelled with: of several with as
/// many, the RCA before the LCA and the lower branch.
pub fn branch_of_ring(ring: &[usize], labeled: &LabeledMesh) -> Result<(Vessel, u32), String> {
    let on_ring = labeled.mask(ring);
    let mut best: Option<((Vessel, u32), usize)> = None;
    for vessel in Vessel::ALL {
        for (&branch_id, vertices) in labeled.branches.get(&vessel).into_iter().flatten() {
            let votes = vertices.iter().filter(|&&v| on_ring[v]).count();
            if best.is_none_or(|(_, most)| votes > most) {
                best = Some(((vessel, branch_id), votes));
            }
        }
    }
    match best {
        Some((branch, votes)) if votes > 0 => Ok(branch),
        _ => Err(
            "cutting a clean rim needs the branch labels on the rim's vertices \
             (run label_branches_pair before the removal)"
                .to_string(),
        ),
    }
}

fn branch_sizes(labeled: &LabeledMesh) -> BTreeMap<(Vessel, u32), usize> {
    let mut sizes = BTreeMap::new();
    for vessel in Vessel::ALL {
        for (&branch_id, vertices) in labeled.branches.get(&vessel).into_iter().flatten() {
            sizes.insert((vessel, branch_id), vertices.len());
        }
    }
    sizes
}

/// Index of the contour nearest the opening whose plane has the whole rim on the opening's
/// side, walking away from the opening from the contour nearest the rim (distally for the
/// distal rim, proximally for the proximal one). A plane is unbounded, so far along a curving
/// vessel another one can have the rim on either side; starting at the rim avoids those.
///
/// The plane of a contour is the one the cut takes (see [`CutPlane::from_contour`]).
pub fn nearest_clear_contour(contours: &[Contour], ring: &[Point], end: End) -> Option<usize> {
    let middle = mean(ring);
    let centroid = |contour: &Contour| match contour.centroid {
        Some((x, y, z)) => Point::new(x, y, z),
        None => {
            let points: Vec<Point> = contour
                .points
                .iter()
                .map(|p| Point::new(p.x, p.y, p.z))
                .collect();
            mean(&points)
        }
    };
    let mut start = None;
    let mut nearest = f64::INFINITY;
    for (k, contour) in contours.iter().enumerate() {
        let distance = (centroid(contour) - middle).norm();
        if distance < nearest || start.is_none() {
            nearest = distance;
            start = Some(k);
        }
    }
    let start = start?;
    let (order, sign): (Vec<usize>, f64) = match end {
        End::Distal => ((start..contours.len()).collect(), 1.0),
        End::Proximal => ((0..=start).rev().collect(), -1.0),
    };
    order.into_iter().find(|&k| {
        CutPlane::from_contour(&contours[k]).is_ok_and(|plane| {
            ring.iter()
                .all(|p| sign * (p - plane.origin).dot(&plane.normal) < 0.0)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ccta::discretizing::SurfaceMesh;
    use crate::report::Collected;
    use crate::types::native::{ContourPoint, ContourType, DiscretizedBranch};

    const N: usize = 16;

    fn circle(z: f64, radius: f64) -> Vec<Point> {
        (0..N)
            .map(|i| {
                let a = i as f64 * std::f64::consts::TAU / N as f64;
                Point::new(radius * a.cos(), radius * a.sin(), z)
            })
            .collect()
    }

    /// A tube along z with a ring of vertices at each of `zs`, open at both ends.
    fn tube(zs: &[f64]) -> SurfaceMesh {
        let vertices: Vec<Point> = zs.iter().flat_map(|&z| circle(z, 1.0)).collect();
        let mut faces = Vec::new();
        for layer in 0..zs.len() - 1 {
            for i in 0..N {
                let a = layer * N + i;
                let b = layer * N + (i + 1) % N;
                faces.push([a, b, a + N]);
                faces.push([b, b + N, a + N]);
            }
        }
        SurfaceMesh { vertices, faces }
    }

    fn contour(id: u32, z: f64) -> Contour {
        let points = circle(z, 1.0)
            .iter()
            .enumerate()
            .map(|(i, p)| ContourPoint {
                frame_index: id,
                point_index: i as u32,
                x: p.x,
                y: p.y,
                z: p.z,
                aortic: false,
            })
            .collect();
        Contour {
            id,
            original_frame: id,
            points,
            centroid: Some((0.0, 0.0, z)),
            aortic_thickness: None,
            pulmonary_thickness: None,
            kind: ContourType::Lumen,
        }
    }

    /// A vessel along z in two pieces, from 0 to 4 and from 10 to 14, as a removal of the
    /// stretch between them leaves it, and a tree with a contour every half millimetre.
    fn opened_vessel() -> (LabeledMesh, DiscretizedVesselTree) {
        let lower: Vec<f64> = (0..=8).map(|k| k as f64 * 0.5).collect();
        let upper: Vec<f64> = (0..=8).map(|k| 10.0 + k as f64 * 0.5).collect();
        let (a, b) = (tube(&lower), tube(&upper));
        let offset = a.vertices.len();
        let mut mesh = a;
        mesh.vertices.extend(&b.vertices);
        mesh.faces
            .extend(b.faces.iter().map(|f| f.map(|v| v + offset)));
        let n = mesh.vertices.len();
        let mut labeled = LabeledMesh::new(mesh);
        labeled
            .branches
            .insert(Vessel::Rca, BTreeMap::from([(0, (0..n).collect())]));
        // The rims at the opening: the top ring of the lower piece, the bottom one of the
        // upper piece.
        labeled.rims = vec![
            (offset - N..offset).collect(),
            (offset..offset + N).collect(),
        ];
        let contours = (0..=28)
            .map(|k| contour(k, k as f64 * 0.5 + 0.25))
            .collect();
        let tree = DiscretizedVesselTree {
            discretized_aorta: Vec::new(),
            spacing: 0.5,
            rca: BTreeMap::from([(
                0,
                DiscretizedBranch {
                    contours,
                    parent: None,
                    ostium: None,
                    bifurcations: BTreeMap::new(),
                },
            )]),
            lca: BTreeMap::new(),
            ao_rca: (0.0, 0.0, 0.0),
            ao_lca: (0.0, 0.0, 0.0),
            pts_cusp_rcc: None,
            pts_cusp_lcc: None,
            pts_cusp_acc: None,
            index_stj_slice: None,
            index_aa: None,
        };
        (labeled, tree)
    }

    fn ends() -> (Point, Point) {
        (Point::new(0.0, 0.0, 4.5), Point::new(0.0, 0.0, 9.5))
    }

    #[test]
    fn default_contours_are_the_nearest_clear_of_the_rims() {
        let (labeled, tree) = opened_vessel();
        let contours = &tree.rca[&0].contours;
        // Contour k is at z = k / 2 + 0.25: the first above 10 is 20, the last below 4 is 7.
        let distal = nearest_clear_contour(contours, &circle(10.0, 1.0), End::Distal);
        let proximal = nearest_clear_contour(contours, &circle(4.0, 1.0), End::Proximal);
        assert_eq!((distal, proximal), (Some(20), Some(7)));
        assert_eq!(
            end_target(&labeled, &tree, End::Distal, &labeled.rims[1]),
            Ok((Vessel::Rca, 0, Some(20)))
        );
        // No contour lies proximal of a rim before the first one.
        let before_first = nearest_clear_contour(contours, &circle(0.1, 1.0), End::Proximal);
        assert_eq!(before_first, None);
    }

    #[test]
    fn both_ends_are_cut_flat_and_stored_as_the_rims() {
        let (labeled, tree) = opened_vessel();
        let (prox, dist) = ends();
        let mut report = Collected::default();
        let out = cut_clean_ends(
            &labeled,
            &tree,
            &prox,
            &dist,
            Some(false),
            None,
            None,
            &mut report,
        )
        .unwrap();
        assert_eq!(
            out.used,
            BTreeMap::from([(End::Proximal, 7), (End::Distal, 20)])
        );
        assert!(!out.proximal_is_ostium);
        let z_of = |rim: &[usize]| -> Vec<f64> {
            rim.iter()
                .map(|&v| out.labeled.mesh.vertices[v].z)
                .collect()
        };
        assert!(z_of(&out.labeled.rims[0])
            .iter()
            .all(|z| (z - 3.75).abs() < 1e-9));
        assert!(z_of(&out.labeled.rims[1])
            .iter()
            .all(|z| (z - 10.25).abs() < 1e-9));
        // Nothing is left between the planes.
        assert!(out
            .labeled
            .mesh
            .vertices
            .iter()
            .all(|v| v.z < 3.75 + 1e-9 || v.z > 10.25 - 1e-9));
        let said = report.infos.join("\n");
        assert!(said.contains(
            "Cut the distal end at RCA branch 0 contour 20 (nearest the opening with the \
             whole rim on its side): open rim of"
        ));
        assert!(said.contains("Cut the proximal end at RCA branch 0 contour 7"));
    }

    #[test]
    fn the_ostium_is_not_cut_and_a_slice_can_be_chosen() {
        let (labeled, tree) = opened_vessel();
        let (prox, dist) = ends();
        let mut report = Collected::default();
        let out = cut_clean_ends(
            &labeled,
            &tree,
            &prox,
            &dist,
            Some(true),
            None,
            Some(23),
            &mut report,
        )
        .unwrap();
        assert_eq!(out.used, BTreeMap::from([(End::Distal, 23)]));
        // The cut renumbers the vertices; the proximal rim stays where it was.
        let places = |labeled: &LabeledMesh| -> Vec<Point> {
            labeled.rims[0]
                .iter()
                .map(|&v| labeled.mesh.vertices[v])
                .collect()
        };
        assert_eq!(places(&out.labeled), places(&labeled));
        assert!(report.infos[0].contains("contour 23 (from distal_cut_slice)"));
    }

    #[test]
    fn unusable_slices_are_refused_by_name() {
        let (labeled, tree) = opened_vessel();
        let (prox, dist) = ends();
        let mut report = Collected::default();
        let mut cut = |distal: i64| {
            cut_clean_ends(
                &labeled,
                &tree,
                &prox,
                &dist,
                Some(true),
                None,
                Some(distal),
                &mut report,
            )
            .unwrap_err()
        };
        assert_eq!(
            cut(99),
            "distal_cut_slice=99 is out of range (RCA branch 0 has 29 contours)"
        );
        assert_eq!(
            cut(-1),
            "distal_cut_slice=-1 is out of range (RCA branch 0 has 29 contours)"
        );
        // Contour 15 lies in the opening, where there is no mesh to cut.
        let inside = cut(15);
        assert!(inside.starts_with("cutting the distal end at RCA branch 0 contour 15 failed ("));
        assert!(inside.ends_with("; choose another contour with distal_cut_slice"));
    }

    #[test]
    fn rims_without_branch_labels_are_refused() {
        let (mut labeled, tree) = opened_vessel();
        labeled.branches.clear();
        let (prox, dist) = ends();
        let err = cut_clean_ends(
            &labeled,
            &tree,
            &prox,
            &dist,
            Some(true),
            None,
            None,
            &mut Collected::default(),
        )
        .unwrap_err();
        assert!(err.contains("run label_branches_pair before the removal"));
    }

    #[test]
    fn one_rim_is_left_alone() {
        let (mut labeled, tree) = opened_vessel();
        labeled.rims.truncate(1);
        let (prox, dist) = ends();
        let out = cut_clean_ends(
            &labeled,
            &tree,
            &prox,
            &dist,
            None,
            None,
            None,
            &mut Collected::default(),
        )
        .unwrap();
        assert_eq!(out.labeled, labeled);
        assert!(out.used.is_empty());
        assert!(!out.proximal_is_ostium);
    }
}
