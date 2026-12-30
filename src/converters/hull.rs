//! The convex hull of a point cloud as a closed triangle mesh, and the clusters of a cloud.
//!
//! [`convex_hull`] stands in for `trimesh.convex.convex_hull` (Qhull), [`clusters`] for
//! `scipy.spatial.cKDTree.query_pairs` with `scipy.sparse.csgraph.connected_components`.

use nalgebra::Vector3;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

type Point = Vector3<f64>;

/// A point closer to a plane than this times the size of the cloud lies in the plane.
///
/// The clouds this is made for are frames of points that share a plane up to rounding
/// (about `1e-15` of their size), while points that are meant to lie apart do so by a
/// thousandth of it or more.
const FLATNESS: f64 = 1e-10;

/// Whether `value` is at most `limit`, or no number at all.
fn not_above(value: f64, limit: f64) -> bool {
    value.is_nan() || value <= limit
}

/// One triangle of the hull while it grows.
struct Face {
    vertices: [usize; 3],
    /// The face on the other side of the edge from `vertices[i]` to `vertices[(i + 1) % 3]`.
    neighbours: [usize; 3],
    /// Unit normal, away from the inside.
    normal: Point,
    /// Points above this face that are not part of the hull yet.
    outside: Vec<usize>,
    /// The point of `outside` that is highest above the face, and its height.
    farthest: Option<(usize, f64)>,
    alive: bool,
}

/// A face to grow the hull from, ordered by how far its farthest point is above it.
struct Candidate {
    height: f64,
    face: usize,
    point: usize,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.height
            .total_cmp(&other.height)
            .then(other.face.cmp(&self.face))
    }
}

struct Hull<'a> {
    points: &'a [Point],
    faces: Vec<Face>,
    /// Heights up to this count as zero.
    tolerance: f64,
    queue: BinaryHeap<Candidate>,
    /// Counts the searches for the faces a point replaces.
    round: u64,
    /// For every face the last round that found it replaced.
    marks: Vec<u64>,
}

/// One edge of the rim around the faces a new point replaces.
struct RimEdge {
    from: usize,
    to: usize,
    /// The face that stays, on the other side of the edge.
    beyond: usize,
}

impl Hull<'_> {
    fn height(&self, face: usize, point: usize) -> f64 {
        let face = &self.faces[face];
        face.normal
            .dot(&(self.points[point] - self.points[face.vertices[0]]))
    }

    /// Adds the face `vertices` without neighbours. `None` if it has no area.
    fn add_face(&mut self, vertices: [usize; 3]) -> Option<usize> {
        let [a, b, c] = vertices.map(|v| self.points[v]);
        let cross = (b - a).cross(&(c - a));
        let length = cross.norm();
        if !length.is_finite() || length <= 0.0 {
            return None;
        }
        self.faces.push(Face {
            vertices,
            neighbours: [usize::MAX; 3],
            normal: cross / length,
            outside: Vec::new(),
            farthest: None,
            alive: true,
        });
        Some(self.faces.len() - 1)
    }

    /// Gives each of `points` to the face of `faces` it is highest above, if it is above one.
    fn assign(&mut self, points: &[usize], faces: &[usize]) {
        for &point in points {
            let mut best: Option<(usize, f64)> = None;
            for &face in faces {
                let height = self.height(face, point);
                if height > self.tolerance && best.is_none_or(|(_, highest)| height > highest) {
                    best = Some((face, height));
                }
            }
            if let Some((face, height)) = best {
                let face = &mut self.faces[face];
                face.outside.push(point);
                if face.farthest.is_none_or(|(_, highest)| height > highest) {
                    face.farthest = Some((point, height));
                }
            }
        }
        for &face in faces {
            self.enqueue(face);
        }
    }

    fn enqueue(&mut self, face: usize) {
        if let Some((point, height)) = self.faces[face].farthest {
            self.queue.push(Candidate {
                height,
                face,
                point,
            });
        }
    }

    /// The faces `point` replaces: those reached from `seed` over faces the point is above
    /// or, unless `strict`, level with. A face that would leave a triangle without height at
    /// the rim is replaced as well. The faces are marked with a new [`Hull::round`].
    fn replaced(&mut self, seed: usize, point: usize, strict: bool) -> Vec<usize> {
        self.round += 1;
        self.marks.resize(self.faces.len(), 0);
        self.marks[seed] = self.round;
        let mut replaced = vec![seed];
        let mut stack = vec![seed];
        loop {
            while let Some(face) = stack.pop() {
                for next in self.faces[face].neighbours {
                    let height = self.height(next, point);
                    let seen = if strict {
                        height > self.tolerance
                    } else {
                        height >= -self.tolerance
                    };
                    if self.marks[next] != self.round && seen {
                        self.marks[next] = self.round;
                        replaced.push(next);
                        stack.push(next);
                    }
                }
            }
            // The point on the line of a rim edge lies in the plane of the face beyond it.
            for edge in self.rim(&replaced) {
                let (a, b, p) = (
                    self.points[edge.from],
                    self.points[edge.to],
                    self.points[point],
                );
                let along = b - a;
                let over = (p - a).cross(&along).norm() / along.norm();
                if not_above(over, self.tolerance) && self.marks[edge.beyond] != self.round {
                    self.marks[edge.beyond] = self.round;
                    replaced.push(edge.beyond);
                    stack.push(edge.beyond);
                }
            }
            if stack.is_empty() {
                return replaced;
            }
        }
    }

    /// The edges between one of the `replaced` faces, marked in this round, and a face that
    /// stays, as the replaced face runs them.
    fn rim(&self, replaced: &[usize]) -> Vec<RimEdge> {
        let mut rim = Vec::new();
        for &index in replaced {
            let face = &self.faces[index];
            for side in 0..3 {
                let beyond = face.neighbours[side];
                if self.marks[beyond] != self.round {
                    rim.push(RimEdge {
                        from: face.vertices[side],
                        to: face.vertices[(side + 1) % 3],
                        beyond,
                    });
                }
            }
        }
        rim
    }

    /// The rim as one closed walk, each edge starting where the one before ends. `None` if
    /// the rim is not a single loop that passes every corner once.
    fn walk(rim: Vec<RimEdge>) -> Option<Vec<RimEdge>> {
        if rim.len() < 3 {
            return None;
        }
        let mut next: HashMap<usize, usize> = HashMap::with_capacity(rim.len());
        for (index, edge) in rim.iter().enumerate() {
            if next.insert(edge.from, index).is_some() {
                return None;
            }
        }
        let mut order = Vec::with_capacity(rim.len());
        let mut at = 0;
        for _ in 0..rim.len() {
            order.push(at);
            at = *next.get(&rim[at].to)?;
        }
        if at != 0 {
            return None;
        }
        let mut slots: Vec<Option<RimEdge>> = rim.into_iter().map(Some).collect();
        order.into_iter().map(|index| slots[index].take()).collect()
    }

    /// Makes `point` a corner of the hull: the faces it replaces go, a fan from the point to
    /// their rim comes. `false` if that would not leave a closed surface.
    fn add_point(&mut self, seed: usize, point: usize) -> bool {
        let mut chosen = None;
        for strict in [false, true] {
            let replaced = self.replaced(seed, point, strict);
            let rim = self.rim(&replaced);
            if let Some(walk) = Self::walk(rim) {
                chosen = Some((replaced, walk));
                break;
            }
        }
        let Some((replaced, walk)) = chosen else {
            return false;
        };

        let first_new = self.faces.len();
        for edge in &walk {
            if self.add_face([edge.from, edge.to, point]).is_none() {
                self.faces.truncate(first_new);
                return false;
            }
        }
        let count = walk.len();
        for (i, edge) in walk.iter().enumerate() {
            let new = first_new + i;
            self.faces[new].neighbours = [
                edge.beyond,
                first_new + (i + 1) % count,
                first_new + (i + count - 1) % count,
            ];
            let beyond = &mut self.faces[edge.beyond];
            for side in 0..3 {
                if beyond.vertices[side] == edge.to && beyond.vertices[(side + 1) % 3] == edge.from
                {
                    beyond.neighbours[side] = new;
                }
            }
        }

        let mut orphans = Vec::new();
        for index in replaced {
            let face = &mut self.faces[index];
            face.alive = false;
            face.farthest = None;
            orphans.extend(face.outside.drain(..).filter(|&other| other != point));
        }
        let new_faces: Vec<usize> = (first_new..first_new + count).collect();
        self.assign(&orphans, &new_faces);
        true
    }
}

/// The four corners of a first tetrahedron: two far apart, the one farthest from their line
/// and the one farthest from the plane of these three. `None` if the points lie in a plane.
fn first_corners(points: &[Point], tolerance: f64) -> Option<[usize; 4]> {
    let mut extremes = Vec::with_capacity(6);
    for axis in 0..3 {
        let by_axis = |a: &usize, b: &usize| points[*a][axis].total_cmp(&points[*b][axis]);
        extremes.push((0..points.len()).min_by(by_axis)?);
        extremes.push((0..points.len()).max_by(by_axis)?);
    }
    let mut pair = (extremes[0], extremes[1], -1.0);
    for &a in &extremes {
        for &b in &extremes {
            let distance = (points[a] - points[b]).norm();
            if distance > pair.2 {
                pair = (a, b, distance);
            }
        }
    }
    let (a, b, length) = pair;
    if not_above(length, tolerance) {
        return None;
    }
    let along = (points[b] - points[a]) / length;
    let from_line = |index: usize| (points[index] - points[a]).cross(&along).norm();
    let c = (0..points.len()).max_by(|&i, &j| from_line(i).total_cmp(&from_line(j)))?;
    if not_above(from_line(c), tolerance) {
        return None;
    }
    let normal = along.cross(&(points[c] - points[a])).normalize();
    let from_plane = |index: usize| normal.dot(&(points[index] - points[a]));
    let d =
        (0..points.len()).max_by(|&i, &j| from_plane(i).abs().total_cmp(&from_plane(j).abs()))?;
    if not_above(from_plane(d).abs(), tolerance) {
        return None;
    }
    // The fourth corner below the face of the first three.
    if from_plane(d) > 0.0 {
        Some([a, c, b, d])
    } else {
        Some([a, b, c, d])
    }
}

/// The triangles of the convex hull of `points`, as indices into `points`, facing outwards.
///
/// Every triangle starts at its smallest index and the triangles are sorted. A point is a
/// corner of the hull only if it sticks out: points inside a flat side or on a straight edge
/// are left out, and a flat side is a fan of triangles.
///
/// `None` if the points lie in one plane, on one line or in one place, or if a coordinate is
/// not a number.
pub fn convex_hull(points: &[Point]) -> Option<Vec<[usize; 3]>> {
    if points.len() < 4 || points.iter().any(|p| !p.iter().all(|c| c.is_finite())) {
        return None;
    }
    let mut size: f64 = 0.0;
    for axis in 0..3 {
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for point in points {
            low = low.min(point[axis]);
            high = high.max(point[axis]);
        }
        size = size.max(high - low);
    }
    let tolerance = FLATNESS * size;
    let [a, b, c, d] = first_corners(points, tolerance)?;

    let mut hull = Hull {
        points,
        faces: Vec::new(),
        tolerance,
        queue: BinaryHeap::new(),
        round: 0,
        marks: Vec::new(),
    };
    for vertices in [[a, b, c], [a, d, b], [b, d, c], [c, d, a]] {
        hull.add_face(vertices)?;
    }
    let mut across: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
    for (index, face) in hull.faces.iter().enumerate() {
        for side in 0..3 {
            across.insert(
                (face.vertices[side], face.vertices[(side + 1) % 3]),
                (index, side),
            );
        }
    }
    for index in 0..4 {
        for side in 0..3 {
            let vertices = hull.faces[index].vertices;
            let (other, _) = across[&(vertices[(side + 1) % 3], vertices[side])];
            hull.faces[index].neighbours[side] = other;
        }
    }
    let others: Vec<usize> = (0..points.len())
        .filter(|index| ![a, b, c, d].contains(index))
        .collect();
    hull.assign(&others, &[0, 1, 2, 3]);

    while let Some(candidate) = hull.queue.pop() {
        let face = &hull.faces[candidate.face];
        if !face.alive || face.farthest.map(|(point, _)| point) != Some(candidate.point) {
            continue;
        }
        if !hull.add_point(candidate.face, candidate.point) {
            // The point cannot be added without tearing the surface: the hull stays as it
            // is there, and the face goes on with its next point.
            let outside: Vec<usize> = hull.faces[candidate.face]
                .outside
                .iter()
                .copied()
                .filter(|&point| point != candidate.point)
                .collect();
            let face = &mut hull.faces[candidate.face];
            face.outside.clear();
            face.farthest = None;
            hull.assign(&outside, &[candidate.face]);
        }
    }

    let mut faces: Vec<[usize; 3]> = hull
        .faces
        .iter()
        .filter(|face| face.alive)
        .map(|face| {
            let [a, b, c] = face.vertices;
            if a < b && a < c {
                [a, b, c]
            } else if b < c {
                [b, c, a]
            } else {
                [c, a, b]
            }
        })
        .collect();
    faces.sort_unstable();
    Some(faces)
}

/// The groups of `points` that hang together over steps of at most `link_distance`: two
/// points closer than that are in one group, and so is everything linked to either.
///
/// Each group lists its points in rising order, the groups are ordered by their first point.
/// With a `link_distance` that is not above zero every point is a group of its own.
pub fn clusters(points: &[Point], link_distance: f64) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..points.len()).collect();
    fn root(parent: &mut [usize], mut node: usize) -> usize {
        while parent[node] != node {
            parent[node] = parent[parent[node]];
            node = parent[node];
        }
        node
    }
    fn join(parent: &mut [usize], a: usize, b: usize) {
        let (a, b) = (root(parent, a), root(parent, b));
        // The smaller index stays the root, so a group is named by its first point.
        parent[a.max(b)] = a.min(b);
    }

    if link_distance == f64::INFINITY {
        for index in 1..points.len() {
            join(&mut parent, 0, index);
        }
    } else if link_distance > 0.0 {
        // Cells with a diagonal just below the link distance: all points of a cell are
        // linked, and a point can only link into cells up to two away.
        let cell = link_distance / 3.0_f64.sqrt() * (1.0 - 1e-9);
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for point in points {
            for axis in 0..3 {
                low[axis] = low[axis].min(point[axis]);
                high[axis] = high[axis].max(point[axis]);
            }
        }
        let widest = (0..3)
            .map(|axis| high[axis] - low[axis])
            .fold(0.0, f64::max);
        // Not true for a coordinate that is not a number, or cells too small to count.
        if widest / cell < 1e15 {
            let mut cells: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
            for (index, point) in points.iter().enumerate() {
                let key = [0, 1, 2].map(|axis| ((point[axis] - low[axis]) / cell).floor() as i64);
                cells.entry(key).or_default().push(index);
            }
            let within = link_distance * link_distance;
            for (key, members) in &cells {
                for &member in &members[1..] {
                    join(&mut parent, members[0], member);
                }
                for dx in -2..=2_i64 {
                    for dy in -2..=2_i64 {
                        for dz in -2..=2_i64 {
                            // Every pair of cells once.
                            if (dx, dy, dz) <= (0, 0, 0) {
                                continue;
                            }
                            let other = [key[0] + dx, key[1] + dy, key[2] + dz];
                            let Some(others) = cells.get(&other) else {
                                continue;
                            };
                            if root(&mut parent, members[0]) == root(&mut parent, others[0]) {
                                continue;
                            }
                            let linked = members.iter().any(|&a| {
                                others
                                    .iter()
                                    .any(|&b| (points[a] - points[b]).norm_squared() <= within)
                            });
                            if linked {
                                join(&mut parent, members[0], others[0]);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut group_of_root: HashMap<usize, usize> = HashMap::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for index in 0..points.len() {
        let top = root(&mut parent, index);
        let group = *group_of_root.entry(top).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[group].push(index);
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn p(x: f64, y: f64, z: f64) -> Point {
        Point::new(x, y, z)
    }

    /// Numbers between 0 and 1 that are the same in every run.
    struct Numbers(u64);

    impl Numbers {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn corners(faces: &[[usize; 3]]) -> BTreeSet<usize> {
        faces.iter().flatten().copied().collect()
    }

    fn volume(points: &[Point], faces: &[[usize; 3]]) -> f64 {
        faces
            .iter()
            .map(|face| {
                let [a, b, c] = face.map(|v| points[v]);
                a.dot(&b.cross(&c)) / 6.0
            })
            .sum()
    }

    /// Every edge is run once in each direction, and no point is outside a face.
    fn assert_closed_hull(points: &[Point], faces: &[[usize; 3]], tolerance: f64) {
        let mut edges = HashMap::new();
        for face in faces {
            for side in 0..3 {
                *edges.entry((face[side], face[(side + 1) % 3])).or_insert(0) += 1;
            }
        }
        for (&(from, to), &count) in &edges {
            assert_eq!(count, 1, "edge {from}-{to} is run {count} times");
            assert_eq!(edges.get(&(to, from)), Some(&1), "edge {from}-{to} is open");
        }
        let used = corners(faces);
        assert_eq!(faces.len(), 2 * used.len() - 4);
        for face in faces {
            let [a, b, c] = face.map(|v| points[v]);
            let normal = (b - a).cross(&(c - a)).normalize();
            for point in points {
                assert!(normal.dot(&(point - a)) <= tolerance);
            }
        }
    }

    fn cube_corners() -> Vec<Point> {
        let mut corners = Vec::new();
        for x in [0.0, 1.0] {
            for y in [0.0, 1.0] {
                for z in [0.0, 1.0] {
                    corners.push(p(x, y, z));
                }
            }
        }
        corners
    }

    #[test]
    fn tetrahedron_faces_outwards() {
        let points = [
            p(0.0, 0.0, 0.0),
            p(1.0, 0.0, 0.0),
            p(0.0, 1.0, 0.0),
            p(0.0, 0.0, 1.0),
        ];
        let faces = convex_hull(&points).unwrap();
        assert_eq!(faces, vec![[0, 1, 3], [0, 2, 1], [0, 3, 2], [1, 2, 3]]);
        assert!((volume(&points, &faces) - 1.0 / 6.0).abs() < 1e-15);
    }

    #[test]
    fn only_points_that_stick_out_are_corners() {
        // A grid on and in a box: only the eight corners of the box stick out.
        let mut points = Vec::new();
        for x in 0..4 {
            for y in 0..4 {
                for z in 0..3 {
                    points.push(p(x as f64 * 0.5, y as f64 * 0.5, z as f64 * 0.5 + 100.0));
                }
            }
        }
        let faces = convex_hull(&points).unwrap();
        assert_eq!(
            corners(&faces),
            BTreeSet::from([0, 2, 9, 11, 36, 38, 45, 47])
        );
        assert_eq!(faces.len(), 12);
        assert_closed_hull(&points, &faces, 1e-12);
        assert!((volume(&points, &faces) - 1.5 * 1.5 * 1.0).abs() < 1e-12);

        // Every point twice changes nothing but the indices to choose from.
        let mut twice = cube_corners();
        twice.extend(cube_corners());
        twice.push(p(0.5, 0.5, 0.5));
        twice.push(p(0.5, 0.5, 1.0));
        twice.push(p(0.5, 1.0, 1.0));
        let faces = convex_hull(&twice).unwrap();
        assert_eq!(corners(&faces).len(), 8);
        assert_closed_hull(&twice, &faces, 1e-12);
        assert!((volume(&twice, &faces) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn flat_sides_are_fans() {
        // Two rings of twelve points, one above the other: all 24 points are corners, each
        // ring is closed by ten triangles and each of the twelve sides by two.
        let mut points = Vec::new();
        for z in [0.0, 1.0] {
            for k in 0..12 {
                let angle = k as f64 * std::f64::consts::TAU / 12.0;
                points.push(p(angle.cos(), angle.sin(), z));
            }
        }
        let faces = convex_hull(&points).unwrap();
        assert_eq!(corners(&faces).len(), 24);
        assert_eq!(faces.len(), 44);
        assert_closed_hull(&points, &faces, 1e-12);
        let flat = faces
            .iter()
            .filter(|face| face.iter().all(|&v| v < 12) || face.iter().all(|&v| v >= 12))
            .count();
        assert_eq!(flat, 20);
        let area = 12.0 * 0.5 * (std::f64::consts::TAU / 12.0).sin();
        assert!((volume(&points, &faces) - area).abs() < 1e-12);

        // Many points in the two planes, tilted so that they share them only up to
        // rounding: the corners are those of the two outlines.
        let mut numbers = Numbers(7);
        let tilt = nalgebra::Rotation3::from_euler_angles(0.4, -0.7, 1.1);
        let mut cloud = Vec::new();
        for z in [0.0, 0.8] {
            for _ in 0..400 {
                let (r, angle) = (
                    numbers.next().sqrt(),
                    numbers.next() * std::f64::consts::TAU,
                );
                cloud.push(tilt * p(r * angle.cos(), r * angle.sin(), z) + p(80.0, -40.0, 120.0));
            }
        }
        let faces = convex_hull(&cloud).unwrap();
        assert_closed_hull(&cloud, &faces, 1e-9);
        let used = corners(&faces);
        assert!(used.len() < 120, "{} corners", used.len());
        let low = used.iter().filter(|&&v| v < 400).count();
        let low_faces = faces
            .iter()
            .filter(|face| face.iter().all(|&v| v < 400))
            .count();
        assert_eq!(low_faces, low - 2);
    }

    #[test]
    fn hull_of_a_cloud_holds_all_points() {
        let mut numbers = Numbers(1);
        for count in [5, 20, 300, 4000] {
            let points: Vec<Point> = (0..count)
                .map(|_| p(numbers.next() * 3.0, numbers.next() - 20.0, numbers.next()))
                .collect();
            let faces = convex_hull(&points).unwrap();
            assert_closed_hull(&points, &faces, 1e-9);
            assert!(volume(&points, &faces) > 0.0);
            assert!(faces.windows(2).all(|pair| pair[0] < pair[1]));
            assert!(faces
                .iter()
                .all(|face| face[0] < face[1] && face[0] < face[2]));
        }
    }

    #[test]
    fn no_hull_without_volume() {
        let mut numbers = Numbers(3);
        let flat: Vec<Point> = (0..50)
            .map(|_| p(numbers.next(), numbers.next(), 2.0))
            .collect();
        assert_eq!(convex_hull(&flat), None);
        let line: Vec<Point> = (0..30).map(|k| p(k as f64, 2.0 * k as f64, 0.5)).collect();
        assert_eq!(convex_hull(&line), None);
        assert_eq!(convex_hull(&[p(1.0, 2.0, 3.0); 6]), None);
        assert_eq!(convex_hull(&cube_corners()[..3]), None);
        let mut broken = cube_corners();
        broken[2].y = f64::NAN;
        assert_eq!(convex_hull(&broken), None);
    }

    #[test]
    fn clusters_follow_the_links() {
        // A chain with steps of 1, a gap of 1.5, a second chain, and a point far off.
        let mut points: Vec<Point> = (0..5).map(|k| p(k as f64, 0.0, 0.0)).collect();
        points.extend((0..3).map(|k| p(5.5 + k as f64, 0.0, 0.0)));
        points.push(p(0.0, 50.0, 0.0));
        // The far point comes second in the list: groups are ordered by their first point.
        points.swap(1, 8);
        assert_eq!(
            clusters(&points, 1.0),
            vec![vec![0, 2, 3, 4, 8], vec![1], vec![5, 6, 7]]
        );
        assert_eq!(
            clusters(&points, 1.5),
            vec![vec![0, 2, 3, 4, 5, 6, 7, 8], vec![1]]
        );
        assert_eq!(clusters(&points, 0.99).len(), 9);
        assert_eq!(clusters(&points, 0.0).len(), 9);
        assert_eq!(clusters(&points, -1.0).len(), 9);
        assert_eq!(clusters(&points, f64::NAN).len(), 9);
        assert_eq!(clusters(&points, f64::INFINITY).len(), 1);
        assert_eq!(clusters(&points, 1e300).len(), 1);
        assert_eq!(clusters(&points, 1e-300).len(), 9);
        assert!(clusters(&[], 1.0).is_empty());
    }

    #[test]
    fn clusters_are_those_of_all_pairs() {
        let mut numbers = Numbers(11);
        let points: Vec<Point> = (0..600)
            .map(|_| {
                p(
                    numbers.next() * 10.0,
                    numbers.next() * 10.0,
                    numbers.next() * 2.0,
                )
            })
            .collect();
        for link in [0.3, 0.6, 1.0] {
            // The plain way: join every pair that is close enough.
            let mut group: Vec<usize> = (0..points.len()).collect();
            let mut changed = true;
            while changed {
                changed = false;
                for a in 0..points.len() {
                    for b in 0..a {
                        if (points[a] - points[b]).norm_squared() <= link * link
                            && group[a] != group[b]
                        {
                            let (low, high) = (group[a].min(group[b]), group[a].max(group[b]));
                            for g in &mut group {
                                if *g == high {
                                    *g = low;
                                }
                            }
                            changed = true;
                        }
                    }
                }
            }
            let found = clusters(&points, link);
            assert!(found.len() > 1);
            for members in &found {
                assert!(members.windows(2).all(|pair| pair[0] < pair[1]));
                assert!(members.iter().all(|&m| group[m] == members[0]));
            }
            assert_eq!(found.iter().map(Vec::len).sum::<usize>(), points.len());
            assert!(found.windows(2).all(|pair| pair[0][0] < pair[1][0]));
        }
    }
}
