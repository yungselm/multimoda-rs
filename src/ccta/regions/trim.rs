//! Taking labelled regions out of a mesh, or keeping only them, with the labels following and
//! the rim that opens stored as rings.

use super::boundary::{clean_open_boundary, CleanSettings};
use crate::ccta::discretizing::SurfaceMesh;
use crate::ccta::labeled_mesh::{region, LabeledMesh};
use crate::report::Report;
use std::collections::BTreeSet;

/// What [`remove_vertices`] says about the removal while it works.
pub(super) struct Removal<'a> {
    /// The regions being removed, as the message names them.
    pub names: &'a [&'a str],
    /// How many points the message says were removed.
    pub points: usize,
}

/// Removes the vertices of `regions` and the faces that use them from the mesh. Returns
/// `None` if these regions hold no vertex.
///
/// The rim the removal opens is cleaned (see [`clean_open_boundary`]), reduced to
/// `target_boundaries` rings (`None` keeps every ring) and stored in `rims`; vertices that
/// cannot be part of a clean ring are removed with the regions. Every label follows the mesh,
/// and the removed regions are left empty.
///
/// Rims of branches off the pullback path that leave the removed region are not counted as
/// part of the opening: they stay as they are, with a warning, for the stitch to reconnect.
pub fn remove_regions(
    labeled: &LabeledMesh,
    regions: &[&str],
    target_boundaries: Option<usize>,
    report: &mut dyn Report,
) -> Option<LabeledMesh> {
    let points: usize = regions.iter().map(|name| labeled.region(name).len()).sum();
    let vertices: BTreeSet<usize> = regions
        .iter()
        .flat_map(|name| labeled.region(name).iter().copied())
        .collect();
    if vertices.is_empty() {
        return None;
    }
    let removal = Removal {
        names: regions,
        points,
    };
    let mut trimmed = remove_vertices(labeled, &vertices, target_boundaries, &removal, report);
    for name in regions {
        trimmed.set_region(name, Vec::new());
    }
    Some(trimmed)
}

/// [`remove_regions`] for any set of vertices, which must not be empty.
pub(super) fn remove_vertices(
    labeled: &LabeledMesh,
    vertices: &BTreeSet<usize>,
    target_boundaries: Option<usize>,
    removal: &Removal,
    report: &mut dyn Report,
) -> LabeledMesh {
    let mut keep = vec![true; labeled.mesh.vertices.len()];
    for &v in vertices {
        keep[v] = false;
    }
    let rim = rim_of_kept(&labeled.mesh, &keep);

    // Rims of branches off the pullback path are not part of the opening: unseeded, they
    // stay out of the reduction to `target_boundaries` rings.
    let off_path: BTreeSet<usize> = labeled.region(region::OFF_PATH).iter().copied().collect();
    let attached = rim.intersection(&off_path).count();
    if attached > 0 {
        report.warn(&format!(
            "{attached} off-path vertices border the removed region: branches leaving it \
             stay in the mesh, cut off from the vessel. Pass the discretized tree \
             to the stitch to reconnect them"
        ));
    }
    let on_path: BTreeSet<usize> = rim.difference(&off_path).copied().collect();
    let seeds = if on_path.is_empty() { rim } else { on_path };

    let (trimmed, culled) = trim(labeled, keep, &seeds, target_boundaries, report);

    let names: Vec<String> = removal.names.iter().map(|n| format!("'{n}'")).collect();
    report.info(&format!("Applying removal of '[{}]'", names.join(", ")));
    report.info(&format!("Removed {}", removal.points));
    if culled > 0 {
        report.info(&format!(
            "Culled {culled} unclean boundary vertices from the mesh"
        ));
    }
    let sizes: Vec<usize> = trimmed.rims.iter().map(Vec::len).collect();
    report.info(&format!(
        "Created {} boundary points in {} ring(s): {sizes:?}",
        sizes.iter().sum::<usize>(),
        sizes.len()
    ));
    trimmed
}

/// Keeps only the vertices of `regions` and the faces between them. Returns `None` if these
/// regions hold no vertex.
///
/// The rim is cleaned, reduced and stored like [`remove_regions`] does it, and every label
/// follows the mesh.
pub fn keep_regions(
    labeled: &LabeledMesh,
    regions: &[&str],
    target_boundaries: Option<usize>,
    report: &mut dyn Report,
) -> Option<LabeledMesh> {
    let mut keep = vec![false; labeled.mesh.vertices.len()];
    let mut any = false;
    for name in regions {
        for &v in labeled.region(name) {
            keep[v] = true;
            any = true;
        }
    }
    if !any {
        return None;
    }
    let seeds = rim_of_kept(&labeled.mesh, &keep);
    Some(trim(labeled, keep, &seeds, target_boundaries, report).0)
}

/// The kept vertices that share an edge with a vertex that is not kept.
fn rim_of_kept(mesh: &SurfaceMesh, keep: &[bool]) -> BTreeSet<usize> {
    let mut rim = BTreeSet::new();
    for face in &mesh.faces {
        if face.iter().any(|&v| !keep[v]) {
            rim.extend(face.iter().copied().filter(|&v| keep[v]));
        }
    }
    rim
}

/// The mesh of the `keep` vertices with the rim at `seeds` cleaned: the labels on it, its
/// rims, and how many vertices the cleaning removed on top.
fn trim(
    labeled: &LabeledMesh,
    mut keep: Vec<bool>,
    seeds: &BTreeSet<usize>,
    target_boundaries: Option<usize>,
    report: &mut dyn Report,
) -> (LabeledMesh, usize) {
    let mesh = &labeled.mesh;
    let all_kept = |face: &&[usize; 3], keep: &[bool]| face.iter().all(|&v| keep[v]);
    let faces: Vec<[usize; 3]> = mesh
        .faces
        .iter()
        .filter(|face| all_kept(face, &keep))
        .copied()
        .collect();
    let (culled, rings) = clean_open_boundary(
        &faces,
        &mesh.vertices,
        seeds,
        &CleanSettings::new(target_boundaries),
        report,
    );
    for &v in &culled {
        keep[v] = false;
    }

    let mut new_index = vec![None; keep.len()];
    let mut vertices = Vec::new();
    for (v, _) in keep.iter().enumerate().filter(|(_, &kept)| kept) {
        new_index[v] = Some(vertices.len());
        vertices.push(mesh.vertices[v]);
    }
    let faces = faces
        .iter()
        .filter_map(|face| {
            let [a, b, c] = face.map(|v| new_index[v]);
            Some([a?, b?, c?])
        })
        .collect();

    let mut trimmed = labeled.carried_to(SurfaceMesh { vertices, faces }, &new_index);
    trimmed.rims = rings
        .iter()
        .map(|ring| ring.iter().filter_map(|&v| new_index[v]).collect())
        .collect();
    (trimmed, culled.len())
}

/// The faces that touch at least one of `vertices`, as a mesh of their own with the vertices
/// they use in the order of `mesh`. Unlike [`keep_regions`] this keeps the faces that reach
/// into the neighbouring regions, so regions exported side by side overlap without a gap.
pub fn extract_with_border_faces(mesh: &SurfaceMesh, vertices: &[usize]) -> SurfaceMesh {
    let mut wanted = vec![false; mesh.vertices.len()];
    for &v in vertices {
        wanted[v] = true;
    }
    let faces: Vec<[usize; 3]> = mesh
        .faces
        .iter()
        .filter(|face| face.iter().any(|&v| wanted[v]))
        .copied()
        .collect();
    let mut used = vec![false; mesh.vertices.len()];
    for &v in faces.iter().flatten() {
        used[v] = true;
    }
    let mut new_index = vec![usize::MAX; mesh.vertices.len()];
    let mut kept = Vec::new();
    for (v, _) in used.iter().enumerate().filter(|(_, &used)| used) {
        new_index[v] = kept.len();
        kept.push(mesh.vertices[v]);
    }
    SurfaceMesh {
        vertices: kept,
        faces: faces
            .iter()
            .map(|face| face.map(|v| new_index[v]))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::super::boundary::open_boundary_edges;
    use super::super::boundary::tests::grid;
    use super::*;
    use crate::ccta::labeled_mesh::Vessel;
    use crate::report::Collected;
    use std::collections::BTreeMap;

    /// The 7 x 7 grid with its middle vertex and the six around it as the anomalous region,
    /// the two columns on the right as RCA and the rest as aorta.
    fn labeled() -> LabeledMesh {
        let (vertices, faces) = grid(7);
        let mut labeled = LabeledMesh::new(SurfaceMesh { vertices, faces });
        let middle = vec![16, 17, 23, 24, 25, 31, 32];
        let rca: Vec<usize> = (0..49).filter(|v| v % 7 >= 5).collect();
        let aorta = (0..49).filter(|v| !middle.contains(v) && !rca.contains(v));
        labeled.set_region(region::AORTA, aorta.collect());
        labeled.set_region(region::ANOMALOUS, middle);
        labeled.set_region("rca_points", rca.clone());
        labeled
            .branches
            .insert(Vessel::Rca, BTreeMap::from([(0, rca)]));
        labeled
    }

    #[test]
    fn test_removed_region_leaves_one_ring_and_the_labels_follow() {
        let labeled = labeled();
        let mut report = Collected::default();
        let trimmed =
            remove_regions(&labeled, &["anomalous_points"], Some(1), &mut report).unwrap();

        assert_eq!(trimmed.mesh.vertices.len(), 42);
        assert!(trimmed.region(region::ANOMALOUS).is_empty());
        assert!(trimmed.regions.contains_key(region::ANOMALOUS));
        assert_eq!(trimmed.region(region::AORTA).len(), 28);
        assert_eq!(trimmed.region("rca_points").len(), 14);
        assert_eq!(
            trimmed.branches[&Vessel::Rca][&0],
            trimmed.region("rca_points")
        );
        // Labels name the same places as before.
        let before = labeled.coords(labeled.region("rca_points"));
        assert_eq!(trimmed.coords(trimmed.region("rca_points")), before);

        // The ring is the open edge of the new mesh around the hole.
        assert_eq!(trimmed.rims.len(), 1);
        let ring = &trimmed.rims[0];
        assert_eq!(ring.len(), 12);
        let open = open_boundary_edges(&trimmed.mesh.faces);
        for i in 0..ring.len() {
            let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
            assert!(open.contains(&[a.min(b), a.max(b)]));
        }
        assert_eq!(
            report.infos,
            [
                "Applying removal of '['anomalous_points']'",
                "Removed 7",
                "Created 12 boundary points in 1 ring(s): [12]",
            ]
        );
        assert!(report.warnings.is_empty());
    }

    #[test]
    fn test_nothing_to_remove_or_keep_gives_none() {
        let labeled = labeled();
        let mut report = Collected::default();
        assert!(remove_regions(&labeled, &["no_such_points"], Some(1), &mut report).is_none());
        assert!(remove_regions(&labeled, &[], Some(1), &mut report).is_none());
        assert!(keep_regions(&labeled, &["no_such_points"], Some(1), &mut report).is_none());
        assert_eq!(report, Collected::default());
    }

    #[test]
    fn test_several_regions_are_removed_together_and_named() {
        let labeled = labeled();
        let mut report = Collected::default();
        let regions = ["anomalous_points", "rca_points", "typo_points"];
        let trimmed = remove_regions(&labeled, &regions, None, &mut report).unwrap();
        // The two openings merge, and the rim between them loses its unclean vertices too.
        assert!(trimmed.mesh.vertices.len() <= 28);
        for name in regions {
            assert_eq!(trimmed.regions[name], Vec::<usize>::new());
        }
        assert!(trimmed.branches[&Vessel::Rca][&0].is_empty());
        assert_eq!(
            report.infos[..2],
            [
                "Applying removal of '['anomalous_points', 'rca_points', 'typo_points']'",
                "Removed 21",
            ]
        );
    }

    #[test]
    fn test_off_path_rim_is_warned_about_and_left_out_of_the_opening() {
        // The lower half of the hole's rim is off the pullback path.
        let mut labeled = labeled();
        let below: Vec<usize> = (0..49).filter(|v| v / 7 < 3 && v % 7 < 5).collect();
        labeled.set_region(region::OFF_PATH, below);
        let mut report = Collected::default();
        let trimmed = remove_regions(&labeled, &["anomalous_points"], None, &mut report).unwrap();
        assert_eq!(report.warnings.len(), 1);
        assert!(
            report.warnings[0].starts_with("5 off-path vertices border the removed region:"),
            "{}",
            report.warnings[0]
        );
        // The hole is one rim, so its off-path stretch comes with the seeded rest.
        assert_eq!(trimmed.rims.len(), 1);
        assert_eq!(trimmed.rims[0].len(), 12);
    }

    #[test]
    fn test_kept_region_is_cut_out_with_its_rim() {
        let labeled = labeled();
        let mut report = Collected::default();
        let trimmed = keep_regions(&labeled, &["rca_points"], Some(1), &mut report).unwrap();
        assert_eq!(trimmed.mesh.vertices.len(), 14);
        assert_eq!(trimmed.mesh.faces.len(), 12);
        assert_eq!(trimmed.region("rca_points").len(), 14);
        assert!(trimmed.region(region::AORTA).is_empty());
        // The rim is the column that bordered the rest, as far as it forms a ring: the whole
        // outline of the strip.
        assert_eq!(trimmed.rims.len(), 1);
        assert_eq!(trimmed.rims[0].len(), 14);
        assert_eq!(report, Collected::default());

        let both = keep_regions(
            &labeled,
            &["rca_points", "anomalous_points"],
            None,
            &mut report,
        );
        assert_eq!(both.unwrap().mesh.vertices.len(), 21);
    }

    #[test]
    fn test_extract_keeps_the_faces_that_reach_into_the_neighbours() {
        let labeled = labeled();
        let part = extract_with_border_faces(&labeled.mesh, labeled.region(region::ANOMALOUS));
        // The seven vertices and the ring of twelve around them.
        assert_eq!(part.vertices.len(), 19);
        assert_eq!(part.faces.len(), 24);
        assert!(part.faces.iter().flatten().all(|&v| v < 19));
        // Vertices keep the order of the mesh.
        let heights: Vec<f64> = part.vertices.iter().map(|v| v.y * 7.0 + v.x).collect();
        assert!(heights.windows(2).all(|w| w[0] < w[1]));

        let nothing = extract_with_border_faces(&labeled.mesh, &[]);
        assert!(nothing.vertices.is_empty() && nothing.faces.is_empty());
    }
}
