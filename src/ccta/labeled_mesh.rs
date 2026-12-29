//! A mesh with its labels: which vertices belong to the aorta, the coronaries, their branches
//! and the pullback segment. Vertices are named by their index, where the Python `results`
//! dictionary lists their coordinates.

use super::discretizing::{coord_key, SurfaceMesh};
use std::collections::{BTreeMap, HashMap};

type Coords3 = (f64, f64, f64);

/// Names of the regions the labelling writes. A region is called what its key in the Python
/// `results` dictionary is called.
pub mod region {
    pub const AORTA: &str = "aorta_points";
    /// On the pullback path, before the segment the frames cover.
    pub const PROXIMAL: &str = "proximal_points";
    /// On the pullback path, after the segment.
    pub const DISTAL: &str = "distal_points";
    /// On the pullback path, inside the segment.
    pub const ANOMALOUS: &str = "anomalous_points";
    /// Of the pullback vessel, but not on the pullback path.
    pub const OFF_PATH: &str = "off_path_points";
}

/// A coronary artery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Vessel {
    Rca,
    Lca,
}

impl Vessel {
    pub const ALL: [Vessel; 2] = [Vessel::Rca, Vessel::Lca];

    /// `"rca"` or `"lca"`.
    pub fn name(self) -> &'static str {
        match self {
            Vessel::Rca => "rca",
            Vessel::Lca => "lca",
        }
    }

    /// `"RCA"` or `"LCA"`, as messages write it.
    pub fn upper(self) -> &'static str {
        match self {
            Vessel::Rca => "RCA",
            Vessel::Lca => "LCA",
        }
    }

    pub fn from_name(name: &str) -> Option<Vessel> {
        Vessel::ALL.into_iter().find(|v| v.name() == name)
    }

    /// Region of all its vertices.
    pub fn points_region(self) -> &'static str {
        match self {
            Vessel::Rca => "rca_points",
            Vessel::Lca => "lca_points",
        }
    }

    /// Region of the aortic wall vertices the occlusion removal took from it.
    pub fn removed_region(self) -> &'static str {
        match self {
            Vessel::Rca => "rca_removed_points",
            Vessel::Lca => "lca_removed_points",
        }
    }

    /// Key of its per-branch labels in the Python `results` dictionary.
    pub fn branches_key(self) -> &'static str {
        match self {
            Vessel::Rca => "rca_branches",
            Vessel::Lca => "lca_branches",
        }
    }
}

/// A mesh and the labels of its vertices.
///
/// Every list of vertices of a label is ascending and names a vertex once. Regions may
/// overlap: the proximal region is part of its vessel's region.
#[derive(Debug, Clone, PartialEq)]
pub struct LabeledMesh {
    pub mesh: SurfaceMesh,
    /// Vertices of each named region, see [`region`] and [`Vessel::points_region`].
    pub regions: BTreeMap<String, Vec<usize>>,
    /// Vertices of each coronary by the centerline branch they belong to. The lists of a
    /// vessel share no vertex.
    pub branches: BTreeMap<Vessel, BTreeMap<u32, Vec<usize>>>,
    /// The open rims left where vertices were removed, each in the order of a walk along it
    /// (`"boundary_points_1"`, `"boundary_points_2"`, ... in the Python dictionary).
    pub rims: Vec<Vec<usize>>,
}

impl LabeledMesh {
    /// The mesh without any label.
    pub fn new(mesh: SurfaceMesh) -> Self {
        Self {
            mesh,
            regions: BTreeMap::new(),
            branches: BTreeMap::new(),
            rims: Vec::new(),
        }
    }

    /// Vertices of a region, none if there is no such region.
    pub fn region(&self, name: &str) -> &[usize] {
        self.regions.get(name).map_or(&[], Vec::as_slice)
    }

    /// Sets a region. The vertices may come in any order and more than once.
    pub fn set_region(&mut self, name: &str, mut vertices: Vec<usize>) {
        vertices.sort_unstable();
        vertices.dedup();
        self.regions.insert(name.to_string(), vertices);
    }

    /// Coordinates of vertices, as the labelling functions written for point lists take them.
    pub fn coords(&self, vertices: &[usize]) -> Vec<Coords3> {
        vertices
            .iter()
            .map(|&i| {
                let v = &self.mesh.vertices[i];
                (v.x, v.y, v.z)
            })
            .collect()
    }

    /// The labels on `mesh`, a changed copy of this mesh in which vertex `v` became
    /// `new_index[v]` and is gone where that is `None`. A rim keeps its order and loses the
    /// vertices that are gone.
    pub fn carried_to(&self, mesh: SurfaceMesh, new_index: &[Option<usize>]) -> LabeledMesh {
        let carry = |vertices: &[usize]| -> Vec<usize> {
            let mut carried: Vec<usize> = vertices.iter().filter_map(|&v| new_index[v]).collect();
            carried.sort_unstable();
            carried.dedup();
            carried
        };
        LabeledMesh {
            mesh,
            regions: self
                .regions
                .iter()
                .map(|(name, vertices)| (name.clone(), carry(vertices)))
                .collect(),
            branches: self
                .branches
                .iter()
                .map(|(&vessel, split)| {
                    let split = split.iter().map(|(&k, v)| (k, carry(v))).collect();
                    (vessel, split)
                })
                .collect(),
            rims: self
                .rims
                .iter()
                .map(|rim| rim.iter().filter_map(|&v| new_index[v]).collect())
                .collect(),
        }
    }

    /// Every list of labelled vertices, regions and branches alike.
    pub fn labels_mut(&mut self) -> impl Iterator<Item = &mut Vec<usize>> {
        let branches = self.branches.values_mut().flat_map(BTreeMap::values_mut);
        self.regions.values_mut().chain(branches)
    }

    /// One flag per vertex of the mesh: whether it is among `vertices`.
    pub fn mask(&self, vertices: &[usize]) -> Vec<bool> {
        let mut mask = vec![false; self.mesh.vertices.len()];
        for &i in vertices {
            mask[i] = true;
        }
        mask
    }
}

/// Finds the vertices of a mesh by their coordinates, which have to match bit for bit
/// (`-0.0` counts as `0.0`). Vertices at the same place are found together.
pub struct VertexLookup {
    /// The last vertex at each place.
    last: HashMap<[u64; 3], usize>,
    /// For every vertex the one before it at the same place, itself if there is none.
    previous: Vec<usize>,
}

impl VertexLookup {
    pub fn new(mesh: &SurfaceMesh) -> Self {
        let mut last = HashMap::with_capacity(mesh.vertices.len());
        let mut previous = Vec::with_capacity(mesh.vertices.len());
        for (i, v) in mesh.vertices.iter().enumerate() {
            previous.push(last.insert(coord_key(v.x, v.y, v.z), i).unwrap_or(i));
        }
        Self { last, previous }
    }

    /// The vertex at a point, the last one if there are several.
    pub fn vertex(&self, (x, y, z): Coords3) -> Option<usize> {
        self.last.get(&coord_key(x, y, z)).copied()
    }

    /// The vertices at each of `points`, ascending and each once. Fails with the number of
    /// points that are no vertex of the mesh.
    pub fn vertices(&self, points: &[Coords3]) -> Result<Vec<usize>, usize> {
        match self.found(points) {
            (found, 0) => Ok(found),
            (_, missing) => Err(missing),
        }
    }

    /// The vertices at those of `points` that are vertices of the mesh, ascending and each
    /// once.
    pub fn vertices_on_mesh(&self, points: &[Coords3]) -> Vec<usize> {
        self.found(points).0
    }

    /// The vertices at `points`, ascending and each once, and the number of points that are
    /// no vertex of the mesh.
    fn found(&self, points: &[Coords3]) -> (Vec<usize>, usize) {
        let mut found = Vec::with_capacity(points.len());
        let mut missing = 0;
        for &(x, y, z) in points {
            let Some(&last) = self.last.get(&coord_key(x, y, z)) else {
                missing += 1;
                continue;
            };
            let mut i = last;
            loop {
                found.push(i);
                if self.previous[i] == i {
                    break;
                }
                i = self.previous[i];
            }
        }
        found.sort_unstable();
        found.dedup();
        (found, missing)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mesh() -> SurfaceMesh {
        // Vertices 1 and 3 lie at the same place.
        let vertices = [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (1.0, 0.0, 0.0),
        ];
        SurfaceMesh::new(&vertices, vec![[0, 1, 2], [0, 2, 3]]).unwrap()
    }

    #[test]
    fn test_lookup_finds_every_vertex_at_a_place() {
        let lookup = VertexLookup::new(&mesh());
        assert_eq!(
            lookup.vertices(&[(1.0, 0.0, 0.0), (0.0, 0.0, 0.0)]),
            Ok(vec![0, 1, 3])
        );
        assert_eq!(lookup.vertices(&[(-0.0, 1.0, 0.0)]), Ok(vec![2]));
        assert_eq!(lookup.vertices(&[]), Ok(vec![]));
    }

    #[test]
    fn test_lookup_counts_points_off_the_mesh() {
        let lookup = VertexLookup::new(&mesh());
        let points = [(0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (0.0, 0.0, 1e-12)];
        assert_eq!(lookup.vertices(&points), Err(2));
    }

    #[test]
    fn test_regions_are_kept_ascending_and_unique() {
        let mut labeled = LabeledMesh::new(mesh());
        labeled.set_region(region::AORTA, vec![3, 0, 3, 2]);
        assert_eq!(labeled.region(region::AORTA), [0, 2, 3]);
        assert_eq!(labeled.region("rca_points"), [] as [usize; 0]);
        assert_eq!(labeled.mask(&[0, 3]), [true, false, false, true]);
        assert_eq!(labeled.coords(&[2]), [(0.0, 1.0, 0.0)]);
    }

    #[test]
    fn test_labels_are_carried_to_a_changed_mesh() {
        let mut labeled = LabeledMesh::new(mesh());
        labeled.set_region(region::AORTA, vec![0, 1, 3]);
        labeled
            .branches
            .insert(Vessel::Rca, BTreeMap::from([(0, vec![1, 2]), (1, vec![3])]));
        labeled.rims = vec![vec![3, 0, 2], vec![1]];

        // Vertex 1 is gone, the others move up, and 3 and 0 change places.
        let smaller = SurfaceMesh::new(&[(0.0, 0.0, 0.0); 3], Vec::new()).unwrap();
        let carried = labeled.carried_to(smaller, &[Some(2), None, Some(1), Some(0)]);
        assert_eq!(carried.region(region::AORTA), [0, 2]);
        assert_eq!(carried.branches[&Vessel::Rca][&0], [1]);
        assert_eq!(carried.branches[&Vessel::Rca][&1], [0]);
        assert_eq!(carried.rims, [vec![0, 2, 1], vec![]]);
        assert_eq!(carried.mesh.vertices.len(), 3);

        let mut lists = 0;
        for list in carried.clone().labels_mut() {
            list.push(9);
            lists += 1;
        }
        assert_eq!(lists, 3);
        assert_eq!(VertexLookup::new(&mesh()).vertex((1.0, 0.0, 0.0)), Some(3));
        assert_eq!(VertexLookup::new(&mesh()).vertex((7.0, 0.0, 0.0)), None);
    }

    #[test]
    fn test_vessel_names() {
        assert_eq!(Vessel::from_name("lca"), Some(Vessel::Lca));
        assert_eq!(Vessel::from_name("aorta"), None);
        assert_eq!(Vessel::Rca.points_region(), "rca_points");
        assert_eq!(Vessel::Rca.removed_region(), "rca_removed_points");
        assert_eq!(Vessel::Lca.branches_key(), "lca_branches");
    }
}
