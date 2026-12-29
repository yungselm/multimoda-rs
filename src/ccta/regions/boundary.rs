//! The open rim of a triangle mesh as rings of vertices in walk order.
//!
//! Cutting a labelled region out of a mesh leaves a rim that later steps stitch against. Two
//! entry points, differing in whether the mesh may be changed for it:
//!
//! * [`clean_open_boundary`] is used while trimming. It rejects rim vertices that cannot form
//!   a clean ring and reports them for deletion from the mesh, so that its rings trace the
//!   open edge the mesh then has.
//! * [`order_boundary_rings`] only reads: it reports the rings the faces have.
//!
//! A walk starts at the lowest vertex of a ring and leaves it towards its lower neighbour.

use crate::report::Report;
use nalgebra::Vector3;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The rim as a graph: every rim vertex with the rim vertices it shares an open edge with.
type Rim = BTreeMap<usize, BTreeSet<usize>>;

/// The edges used by exactly one face, each as its two vertices in ascending order, sorted.
pub fn open_boundary_edges(faces: &[[usize; 3]]) -> Vec<[usize; 2]> {
    let mut uses: HashMap<[usize; 2], u32> = HashMap::with_capacity(faces.len() * 3 / 2);
    for face in faces {
        for k in 0..3 {
            let (a, b) = (face[k], face[(k + 1) % 3]);
            *uses.entry([a.min(b), a.max(b)]).or_default() += 1;
        }
    }
    let mut open: Vec<[usize; 2]> = uses
        .into_iter()
        .filter(|&(_, n)| n == 1)
        .map(|(edge, _)| edge)
        .collect();
    open.sort_unstable();
    open
}

/// The rim of the faces that use none of the `dropped` vertices. Built from open edges only,
/// so that an inner edge between two rim vertices cannot invent a junction or split a ring.
fn rim_of(faces: &[[usize; 3]], dropped: &BTreeSet<usize>) -> Rim {
    let edges = if dropped.is_empty() {
        open_boundary_edges(faces)
    } else {
        let kept: Vec<[usize; 3]> = faces
            .iter()
            .filter(|face| face.iter().all(|v| !dropped.contains(v)))
            .copied()
            .collect();
        open_boundary_edges(&kept)
    };
    let mut rim = Rim::new();
    for [a, b] in edges {
        rim.entry(a).or_default().insert(b);
        rim.entry(b).or_default().insert(a);
    }
    rim
}

/// The connected parts of `rim` that hold at least one seed, all of it without seeds.
///
/// Whole parts are selected, and not the edges between two seeds: a hole that merges with an
/// opening the mesh already had keeps the stretch of that opening, which has no removed
/// neighbour.
fn rims_touching(rim: Rim, seeds: &BTreeSet<usize>) -> Rim {
    if seeds.is_empty() {
        return rim;
    }
    let mut keep: BTreeSet<usize> = BTreeSet::new();
    let mut unvisited: BTreeSet<usize> = rim.keys().copied().collect();
    while let Some(start) = unvisited.pop_first() {
        let mut part = BTreeSet::from([start]);
        let mut stack = vec![start];
        while let Some(v) = stack.pop() {
            for &w in &rim[&v] {
                if part.insert(w) {
                    unvisited.remove(&w);
                    stack.push(w);
                }
            }
        }
        if part.iter().any(|v| seeds.contains(v)) {
            keep.extend(part);
        }
    }
    rim.into_iter().filter(|(v, _)| keep.contains(v)).collect()
}

/// Every connected part of `rim` as a list of vertices in walk order.
fn walk_rings(rim: &Rim) -> Vec<Vec<usize>> {
    let mut remaining: BTreeSet<usize> = rim.keys().copied().collect();
    let mut rings = Vec::new();
    while let Some(start) = remaining.pop_first() {
        let mut ring = vec![start];
        let (mut previous, mut current) = (usize::MAX, start);
        while let Some(&next) = rim[&current]
            .iter()
            .find(|&&n| n != previous && remaining.contains(&n))
        {
            ring.push(next);
            remaining.remove(&next);
            (previous, current) = (current, next);
        }
        rings.push(ring);
    }
    rings
}

/// `ring` without its spikes: vertices the rim runs out to and straight back from, so that
/// the two edges leaving them point nearly the same way (cosine above `cos_threshold`, where
/// an ordinary rim vertex has them nearly opposite). Removing a tip can expose the next, so
/// the ring is searched again after every removal. `ring` is a closed cycle.
fn despike_ring(ring: &[usize], vertices: &[Vector3<f64>], cos_threshold: f64) -> Vec<usize> {
    let mut points = ring.to_vec();
    let mut changed = true;
    while changed && points.len() > 3 {
        changed = false;
        let m = points.len();
        for i in 0..m {
            let here = vertices[points[i]];
            let back = vertices[points[(i + m - 1) % m]] - here;
            let ahead = vertices[points[(i + 1) % m]] - here;
            let (n1, n2) = (back.norm(), ahead.norm());
            if n1 == 0.0 || n2 == 0.0 {
                continue;
            }
            if back.dot(&ahead) / (n1 * n2) > cos_threshold {
                points.remove(i);
                changed = true;
                break;
            }
        }
    }
    points
}

/// Joins the two arcs whose ends are nearest until `target` arcs are left, each time turning
/// the arcs so that those two ends meet.
fn join_rings(rings: Vec<Vec<usize>>, vertices: &[Vector3<f64>], target: usize) -> Vec<Vec<usize>> {
    let mut arcs = rings;
    while arcs.len() > target.max(1) {
        let mut nearest = f64::INFINITY;
        let mut best = (0, 1, false, false);
        for a in 0..arcs.len() {
            for b in a + 1..arcs.len() {
                let ends_a = [(arcs[a][0], true), (arcs[a][arcs[a].len() - 1], false)];
                let ends_b = [(arcs[b][0], false), (arcs[b][arcs[b].len() - 1], true)];
                for (end_a, flip_a) in ends_a {
                    for (end_b, flip_b) in ends_b {
                        let distance = (vertices[end_a] - vertices[end_b]).norm();
                        if distance < nearest {
                            nearest = distance;
                            best = (a, b, flip_a, flip_b);
                        }
                    }
                }
            }
        }
        let (a, b, flip_a, flip_b) = best;
        let second = arcs.remove(b);
        let mut joined = arcs.remove(a);
        if flip_a {
            joined.reverse();
        }
        if flip_b {
            joined.extend(second.into_iter().rev());
        } else {
            joined.extend(second);
        }
        arcs.push(joined);
    }
    arcs
}

/// The rings largest first, reduced to `target` of them (`None` keeps them all). Surplus rings
/// are joined at their nearest ends. With `report` that join is announced, because it bridges
/// a gap that is no mesh edge: `target` is too low for this region, or the pieces are
/// separate rims.
fn reduce_rings(
    rings: Vec<Vec<usize>>,
    vertices: &[Vector3<f64>],
    target: Option<usize>,
    report: Option<&mut dyn Report>,
) -> Vec<Vec<usize>> {
    let mut rings: Vec<Vec<usize>> = rings.into_iter().filter(|ring| !ring.is_empty()).collect();
    rings.sort_by_key(|ring| std::cmp::Reverse(ring.len()));
    let Some(target) = target.filter(|&target| rings.len() > target) else {
        return rings;
    };
    if let Some(report) = report {
        let sizes: Vec<usize> = rings.iter().map(Vec::len).collect();
        report.info(&format!(
            "Warning: boundary has {} rings {sizes:?} but target_boundaries={target}; \
             joining by nearest endpoints.",
            rings.len()
        ));
    }
    let mut joined = join_rings(rings, vertices, target);
    joined.sort_by_key(|ring| std::cmp::Reverse(ring.len()));
    joined.truncate(target);
    joined
}

/// The open boundary of `faces` as rings in walk order, largest first, without changing the
/// mesh. With `seeds` only the rims that hold one of them are reported. `target` reduces the
/// rings to that many by joining them; `None` reports every ring found.
pub fn order_boundary_rings(
    faces: &[[usize; 3]],
    vertices: &[Vector3<f64>],
    seeds: &BTreeSet<usize>,
    target: Option<usize>,
) -> Vec<Vec<usize>> {
    let rim = rims_touching(rim_of(faces, &BTreeSet::new()), seeds);
    reduce_rings(walk_rings(&rim), vertices, target, None)
}

/// How [`clean_open_boundary`] cleans a rim.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CleanSettings {
    /// Number of rings the rim should end up as, `None` keeps every ring.
    pub target: Option<usize>,
    /// A rim vertex whose two edges enclose an angle with a cosine above this is a spike.
    pub despike_cos: f64,
    /// Bound on the number of times the rim is derived again.
    pub max_rounds: usize,
}

impl CleanSettings {
    pub fn new(target: Option<usize>) -> Self {
        Self {
            target,
            despike_cos: 0.0,
            max_rounds: 64,
        }
    }
}

/// Finds the rim vertices that cannot be part of a clean ring: stragglers, dangling hairs,
/// pinch junctions and sharp spikes. Returns them, to be deleted from the mesh, and the rings
/// the mesh has without them.
///
/// Deleting a vertex removes its faces and so exposes a new rim, hence the rounds: the rim is
/// derived again from the surviving faces until nothing more is rejected. `seeds` are vertices
/// on the rim of interest, so that other openings (the aorta inlet) are left alone; without
/// seeds every rim is cleaned.
pub fn clean_open_boundary(
    faces: &[[usize; 3]],
    vertices: &[Vector3<f64>],
    seeds: &BTreeSet<usize>,
    settings: &CleanSettings,
    report: &mut dyn Report,
) -> (BTreeSet<usize>, Vec<Vec<usize>>) {
    let mut dropped: BTreeSet<usize> = BTreeSet::new();
    let mut seeds = seeds.clone();

    for _ in 0..settings.max_rounds {
        let rim = rims_touching(rim_of(faces, &dropped), &seeds);
        if rim.is_empty() {
            return (dropped, Vec::new());
        }
        // The whole rim becomes the seed, so that vertices this round exposes are still
        // known to be part of it in the next.
        seeds.extend(rim.keys().copied());

        // On a clean rim every vertex has two neighbours. Fewer is a straggler, more a pinch.
        let bad: Vec<usize> = rim
            .iter()
            .filter(|(_, neighbours)| neighbours.len() != 2)
            .map(|(&v, _)| v)
            .collect();
        if !bad.is_empty() {
            dropped.extend(bad);
            continue;
        }

        let rings = walk_rings(&rim);
        let mut spikes: Vec<usize> = Vec::new();
        for ring in &rings {
            let kept = despike_ring(ring, vertices, settings.despike_cos);
            if kept.len() < ring.len() {
                let kept: BTreeSet<usize> = kept.into_iter().collect();
                spikes.extend(ring.iter().copied().filter(|v| !kept.contains(v)));
            }
        }
        if spikes.is_empty() {
            let rings = reduce_rings(rings, vertices, settings.target, Some(report));
            return (dropped, rings);
        }
        dropped.extend(spikes);
    }

    // Out of rounds: the rim as it stands now, not a stale one.
    let rim = rims_touching(rim_of(faces, &dropped), &seeds);
    let rings = reduce_rings(walk_rings(&rim), vertices, settings.target, Some(report));
    (dropped, rings)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::report::Collected;

    /// A flat grid of `n` x `n` vertices at unit distance, each square split in two.
    pub(crate) fn grid(n: usize) -> (Vec<Vector3<f64>>, Vec<[usize; 3]>) {
        let vertices = (0..n * n)
            .map(|i| Vector3::new((i % n) as f64, (i / n) as f64, 0.0))
            .collect();
        let mut faces = Vec::new();
        for row in 0..n - 1 {
            for col in 0..n - 1 {
                let a = row * n + col;
                faces.push([a, a + 1, a + n + 1]);
                faces.push([a, a + n + 1, a + n]);
            }
        }
        (vertices, faces)
    }

    fn without(faces: &[[usize; 3]], gone: &[usize]) -> Vec<[usize; 3]> {
        faces
            .iter()
            .filter(|f| f.iter().all(|v| !gone.contains(v)))
            .copied()
            .collect()
    }

    fn set(vertices: &[usize]) -> BTreeSet<usize> {
        vertices.iter().copied().collect()
    }

    /// Whether consecutive vertices of `ring`, the last and the first too, share an open edge.
    fn is_closed_walk(ring: &[usize], faces: &[[usize; 3]]) -> bool {
        let open = open_boundary_edges(faces);
        (0..ring.len()).all(|i| {
            let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
            open.contains(&[a.min(b), a.max(b)])
        })
    }

    #[test]
    fn test_open_edges_are_those_of_one_face() {
        assert!(open_boundary_edges(&[]).is_empty());
        let tetrahedron = [[0, 1, 2], [0, 3, 1], [1, 3, 2], [0, 2, 3]];
        assert!(open_boundary_edges(&tetrahedron).is_empty());
        assert_eq!(
            open_boundary_edges(&tetrahedron[..3]),
            [[0, 2], [0, 3], [2, 3]]
        );
        let (_, faces) = grid(3);
        assert_eq!(open_boundary_edges(&faces).len(), 8);
    }

    #[test]
    fn test_rings_start_at_their_lowest_vertex_and_follow_open_edges() {
        let (vertices, faces) = grid(5);
        let holed = without(&faces, &[12]);
        let rings = order_boundary_rings(&holed, &vertices, &set(&[]), None);
        assert_eq!(rings.len(), 2);
        assert_eq!(rings[0].len(), 16, "the outline comes first, it is longer");
        assert_eq!(rings[1], [6, 7, 13, 18, 17, 11]);
        assert_eq!(rings[0][..2], [0, 1]);
        for ring in &rings {
            assert!(is_closed_walk(ring, &holed));
        }

        // Seeds pick the rim they lie on.
        let seeded = order_boundary_rings(&holed, &vertices, &set(&[7]), None);
        assert_eq!(seeded, [rings[1].clone()]);
        assert!(order_boundary_rings(&holed, &vertices, &set(&[12]), None).is_empty());
    }

    #[test]
    fn test_surplus_rings_are_joined_at_their_nearest_ends() {
        let (vertices, faces) = grid(5);
        let holed = without(&faces, &[12]);
        let joined = order_boundary_rings(&holed, &vertices, &set(&[]), Some(1));
        assert_eq!(joined.len(), 1);
        assert_eq!(joined[0].len(), 22);

        // Two arcs along x: the nearest ends are the end of the first and the start of the
        // second, so neither is turned.
        let line: Vec<Vector3<f64>> = (0..6).map(|i| Vector3::new(i as f64, 0.0, 0.0)).collect();
        let arcs = vec![vec![0, 1, 2], vec![3, 4, 5]];
        assert_eq!(join_rings(arcs, &line, 1), [[0, 1, 2, 3, 4, 5]]);
        // Both are turned when their starts are nearest.
        let arcs = vec![vec![2, 1, 0], vec![3, 4, 5]];
        assert_eq!(join_rings(arcs, &line, 1), [[0, 1, 2, 3, 4, 5]]);
        let arcs = vec![vec![0, 1, 2], vec![5, 4, 3]];
        assert_eq!(join_rings(arcs, &line, 1), [[0, 1, 2, 3, 4, 5]]);
    }

    #[test]
    fn test_spikes_are_taken_out_of_a_ring() {
        // A square with a tip the ring runs out to and back from, between 1 and 2.
        let points = [
            (0.0, 0.0),
            (2.0, 0.0),
            (2.05, 3.0),
            (2.1, 0.0),
            (4.0, 0.0),
            (4.0, 4.0),
            (0.0, 4.0),
        ];
        let vertices: Vec<Vector3<f64>> = points
            .iter()
            .map(|&(x, y)| Vector3::new(x, y, 0.0))
            .collect();
        let ring: Vec<usize> = (0..7).collect();
        assert_eq!(despike_ring(&ring, &vertices, 0.0), [0, 1, 3, 4, 5, 6]);
        // Right angles are no spikes at this threshold, and a triangle is left alone.
        assert_eq!(despike_ring(&[0, 4, 5, 6], &vertices, 0.0), [0, 4, 5, 6]);
        assert_eq!(despike_ring(&[1, 2, 3], &vertices, 0.0), [1, 2, 3]);
    }

    #[test]
    fn test_a_clean_hole_needs_no_culling() {
        let (vertices, faces) = grid(5);
        let holed = without(&faces, &[12]);
        let mut report = Collected::default();
        let (dropped, rings) = clean_open_boundary(
            &holed,
            &vertices,
            &set(&[6, 7, 11]),
            &CleanSettings::new(Some(1)),
            &mut report,
        );
        assert!(dropped.is_empty());
        assert_eq!(rings, [[6, 7, 13, 18, 17, 11]]);
        assert_eq!(report, Collected::default());
    }

    #[test]
    fn test_a_pinch_is_cut_out_until_the_rim_is_clean() {
        // The holes of the vertices 6 and 18 meet in vertex 12 (and open to the outline).
        let (vertices, faces) = grid(5);
        let holed = without(&faces, &[6, 18]);
        let rim = rim_of(&holed, &BTreeSet::new());
        assert_eq!(rim[&12].len(), 4, "vertex 12 is a pinch between the holes");

        let mut report = Collected::default();
        let (dropped, rings) = clean_open_boundary(
            &holed,
            &vertices,
            &set(&[12]),
            &CleanSettings::new(None),
            &mut report,
        );
        assert!(dropped.contains(&12));
        let cleaned = without(&holed, &dropped.iter().copied().collect::<Vec<_>>());
        for ring in &rings {
            assert!(ring.len() >= 3);
            assert!(is_closed_walk(ring, &cleaned));
            assert!(ring.iter().all(|v| !dropped.contains(v)));
        }
        // Every vertex of the cleaned rim has two neighbours.
        let rim = rims_touching(rim_of(&cleaned, &BTreeSet::new()), &set(&rings[0]));
        assert!(rim.values().all(|neighbours| neighbours.len() == 2));
    }

    #[test]
    fn test_joining_rings_while_cleaning_is_announced() {
        // Two holes well apart and away from the outline.
        let (vertices, faces) = grid(9);
        let holed = without(&faces, &[20, 50]);
        let mut report = Collected::default();
        let seeds = set(&[10, 40]);
        let (dropped, rings) = clean_open_boundary(
            &holed,
            &vertices,
            &seeds,
            &CleanSettings::new(Some(1)),
            &mut report,
        );
        assert!(dropped.is_empty());
        assert_eq!(rings.len(), 1);
        assert_eq!(rings[0].len(), 12);
        assert_eq!(
            report.infos,
            [
                "Warning: boundary has 2 rings [6, 6] but target_boundaries=1; \
              joining by nearest endpoints."
            ]
        );

        let (_, both) = clean_open_boundary(
            &holed,
            &vertices,
            &seeds,
            &CleanSettings::new(Some(2)),
            &mut report,
        );
        assert_eq!(both.len(), 2);
        assert_eq!(report.infos.len(), 1);
    }

    #[test]
    fn test_no_rim_at_the_seeds_gives_nothing() {
        let tetrahedron = [[0, 1, 2], [0, 3, 1], [1, 3, 2], [0, 2, 3]];
        let vertices = vec![Vector3::zeros(); 4];
        let (dropped, rings) = clean_open_boundary(
            &tetrahedron,
            &vertices,
            &set(&[0]),
            &CleanSettings::new(Some(1)),
            &mut Collected::default(),
        );
        assert!(dropped.is_empty() && rings.is_empty());
    }
}
