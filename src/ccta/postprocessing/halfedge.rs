//! A triangle mesh as halfedges: what the remesher needs to split, collapse and flip edges.
//!
//! Every edge is two halfedges, `2 * e` and `2 * e + 1`, one in each direction. A halfedge
//! knows the vertex it points to, the face on its left (none on an open boundary) and the
//! next and the previous halfedge around that face or along that boundary. A vertex on a
//! boundary keeps its boundary halfedge as its outgoing one, so that "is on a boundary" is
//! one look-up.
//!
//! The connectivity and the three edge operations follow the `SurfaceMesh` of the Polygon
//! Mesh Processing Library (pmp-library 3.0, MIT licence, Copyright 2011-2020 the Polygon
//! Mesh Processing Library developers, Copyright 2001-2005 by Computer Graphics Group, RWTH
//! Aachen), written out for triangles only.

use std::collections::HashMap;

use nalgebra::Vector3;

use crate::ccta::discretizing::SurfaceMesh;

/// No vertex, halfedge or face.
pub(super) const NONE: usize = usize::MAX;

/// A manifold, consistently wound triangle mesh as halfedges.
#[derive(Debug, Clone)]
pub(super) struct HalfedgeMesh {
    pub points: Vec<Vector3<f64>>,
    /// An outgoing halfedge of every vertex, the boundary one if it has one.
    vertex_halfedge: Vec<usize>,
    to_vertex: Vec<usize>,
    face: Vec<usize>,
    next: Vec<usize>,
    prev: Vec<usize>,
    face_halfedge: Vec<usize>,
    vertex_deleted: Vec<bool>,
    edge_deleted: Vec<bool>,
    face_deleted: Vec<bool>,
}

/// Where the vertices and edges that are left came from, after
/// [`HalfedgeMesh::garbage_collection`]: `vertices[new] = old`.
pub(super) struct Kept {
    pub vertices: Vec<usize>,
    pub edges: Vec<usize>,
}

impl HalfedgeMesh {
    /// The halfedges of `mesh`. Refused if more than two faces meet at an edge, if two faces
    /// run along an edge in the same direction, or if the faces at a vertex are more than
    /// one fan. Vertices without a face are kept, as vertices without halfedges.
    pub fn from_surface(mesh: &SurfaceMesh) -> Result<Self, String> {
        let n_vertices = mesh.vertices.len();
        let mut halfedges: HashMap<(usize, usize), usize> =
            HashMap::with_capacity(3 * mesh.faces.len());
        let mut to_vertex = Vec::with_capacity(3 * mesh.faces.len());
        let mut face = Vec::with_capacity(3 * mesh.faces.len());
        let mut face_halfedge = Vec::with_capacity(mesh.faces.len());
        let mut inner = Vec::with_capacity(mesh.faces.len());

        for (f, corners) in mesh.faces.iter().enumerate() {
            let [a, b, c] = *corners;
            if a == b || b == c || c == a || a.max(b).max(c) >= n_vertices {
                return Err(format!("face {f} is not a triangle of the mesh"));
            }
            let mut of_face = [NONE; 3];
            for (k, (from, to)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
                let h = match halfedges.get(&(from, to)) {
                    Some(&h) => h,
                    None => {
                        let h = to_vertex.len();
                        to_vertex.extend([to, from]);
                        face.extend([NONE, NONE]);
                        halfedges.insert((from, to), h);
                        halfedges.insert((to, from), h + 1);
                        h
                    }
                };
                if face[h] != NONE {
                    return Err(format!(
                        "the edge between vertices {from} and {to} has more than two faces, \
                         or two that wind against each other"
                    ));
                }
                face[h] = f;
                of_face[k] = h;
            }
            face_halfedge.push(of_face[0]);
            inner.push(of_face);
        }

        let n_halfedges = to_vertex.len();
        let mut next = vec![NONE; n_halfedges];
        let mut prev = vec![NONE; n_halfedges];
        for of_face in &inner {
            for k in 0..3 {
                next[of_face[k]] = of_face[(k + 1) % 3];
                prev[of_face[(k + 1) % 3]] = of_face[k];
            }
        }

        // Along a boundary the next halfedge is the one that leaves the vertex this one
        // points to. There is one only if the faces at that vertex are one fan.
        let mut vertex_halfedge = vec![NONE; n_vertices];
        let mut leaving_boundary = vec![NONE; n_vertices];
        for h in 0..n_halfedges {
            let from = to_vertex[h ^ 1];
            if face[h] == NONE {
                if leaving_boundary[from] != NONE {
                    return Err(format!("vertex {from} lies on more than one open boundary"));
                }
                leaving_boundary[from] = h;
                vertex_halfedge[from] = h;
            } else if vertex_halfedge[from] == NONE {
                vertex_halfedge[from] = h;
            }
        }
        for h in 0..n_halfedges {
            if face[h] == NONE {
                let following = leaving_boundary[to_vertex[h]];
                if following == NONE {
                    return Err(format!(
                        "the open boundary does not go on at vertex {}",
                        to_vertex[h]
                    ));
                }
                next[h] = following;
                prev[following] = h;
            }
        }

        let result = HalfedgeMesh {
            points: mesh.vertices.clone(),
            vertex_halfedge,
            to_vertex,
            face,
            next,
            prev,
            face_halfedge,
            vertex_deleted: vec![false; n_vertices],
            edge_deleted: vec![false; n_halfedges / 2],
            face_deleted: vec![false; mesh.faces.len()],
        };

        // One fan per vertex: going round a vertex must meet all halfedges that leave it.
        let mut leaving = vec![0usize; n_vertices];
        for h in 0..n_halfedges {
            leaving[result.origin(h)] += 1;
        }
        for (v, &count) in leaving.iter().enumerate() {
            if count != 0 && result.valence(v) != count {
                return Err(format!("the faces at vertex {v} are more than one fan"));
            }
        }
        Ok(result)
    }

    /// The faces that are left, with the vertices that still have one, in the order they had.
    /// The second value says where each vertex came from: `kept[new] = old`.
    pub fn to_surface(&self) -> (SurfaceMesh, Vec<usize>) {
        let corners = |f: usize| {
            let h = self.face_halfedge[f];
            [
                self.origin(h),
                self.to_vertex[h],
                self.to_vertex[self.next[h]],
            ]
        };
        let mut used = vec![false; self.points.len()];
        for f in self.faces() {
            for v in corners(f) {
                used[v] = true;
            }
        }
        let kept: Vec<usize> = (0..self.points.len()).filter(|&v| used[v]).collect();
        let mut new_index = vec![NONE; self.points.len()];
        for (new, &old) in kept.iter().enumerate() {
            new_index[old] = new;
        }
        let mesh = SurfaceMesh {
            vertices: kept.iter().map(|&old| self.points[old]).collect(),
            faces: self
                .faces()
                .map(|f| corners(f).map(|v| new_index[v]))
                .collect(),
        };
        (mesh, kept)
    }

    // ---- sizes and iteration --------------------------------------------------------------

    /// Vertices, deleted ones included: the length of a list with a value per vertex.
    pub fn vertex_slots(&self) -> usize {
        self.points.len()
    }

    /// Edges, deleted ones included.
    pub fn edge_slots(&self) -> usize {
        self.edge_deleted.len()
    }

    #[cfg(test)]
    pub fn n_faces(&self) -> usize {
        self.face_deleted.iter().filter(|&&d| !d).count()
    }

    /// The vertices that are not deleted and have a face.
    pub fn vertices(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.points.len())
            .filter(|&v| !self.vertex_deleted[v] && self.vertex_halfedge[v] != NONE)
    }

    pub fn faces(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.face_deleted.len()).filter(|&f| !self.face_deleted[f])
    }

    pub fn is_edge_deleted(&self, e: usize) -> bool {
        self.edge_deleted[e]
    }

    // ---- connectivity ---------------------------------------------------------------------

    pub fn to_vertex(&self, h: usize) -> usize {
        self.to_vertex[h]
    }

    pub fn origin(&self, h: usize) -> usize {
        self.to_vertex[h ^ 1]
    }

    pub fn next(&self, h: usize) -> usize {
        self.next[h]
    }

    pub fn prev(&self, h: usize) -> usize {
        self.prev[h]
    }

    /// The two vertices of edge `e`.
    pub fn edge_vertices(&self, e: usize) -> (usize, usize) {
        (self.to_vertex[2 * e], self.to_vertex[2 * e + 1])
    }

    /// Whether halfedge `h` runs along an open boundary, with no face on its left.
    pub fn is_boundary_halfedge(&self, h: usize) -> bool {
        self.face[h] == NONE
    }

    pub fn is_boundary_edge(&self, e: usize) -> bool {
        self.face[2 * e] == NONE || self.face[2 * e + 1] == NONE
    }

    pub fn is_boundary_vertex(&self, v: usize) -> bool {
        let h = self.vertex_halfedge[v];
        h == NONE || self.face[h] == NONE
    }

    /// The halfedges that leave `v`, counterclockwise, starting with its own.
    pub fn outgoing(&self, v: usize) -> Outgoing<'_> {
        let start = self.vertex_halfedge[v];
        Outgoing {
            mesh: self,
            start,
            current: start,
            done: start == NONE,
        }
    }

    /// The vertices that share an edge with `v`.
    pub fn neighbours(&self, v: usize) -> impl Iterator<Item = usize> + '_ {
        self.outgoing(v).map(|h| self.to_vertex[h])
    }

    pub fn valence(&self, v: usize) -> usize {
        self.outgoing(v).count()
    }

    /// The halfedge from `a` to `b`, if they share an edge.
    pub fn find_halfedge(&self, a: usize, b: usize) -> Option<usize> {
        self.outgoing(a).find(|&h| self.to_vertex[h] == b)
    }

    // ---- changes --------------------------------------------------------------------------

    fn new_vertex(&mut self, point: Vector3<f64>) -> usize {
        self.points.push(point);
        self.vertex_halfedge.push(NONE);
        self.vertex_deleted.push(false);
        self.points.len() - 1
    }

    /// A new edge without faces; the halfedge from `from` to `to` comes back.
    fn new_edge(&mut self, from: usize, to: usize) -> usize {
        let h = self.to_vertex.len();
        self.to_vertex.extend([to, from]);
        self.face.extend([NONE, NONE]);
        self.next.extend([NONE, NONE]);
        self.prev.extend([NONE, NONE]);
        self.edge_deleted.push(false);
        h
    }

    fn new_face(&mut self) -> usize {
        self.face_halfedge.push(NONE);
        self.face_deleted.push(false);
        self.face_halfedge.len() - 1
    }

    fn set_next(&mut self, h: usize, following: usize) {
        self.next[h] = following;
        self.prev[following] = h;
    }

    /// Lets `v` keep its boundary halfedge as its outgoing one, if it has one.
    fn adjust_outgoing_halfedge(&mut self, v: usize) {
        let start = self.vertex_halfedge[v];
        if start == NONE {
            return;
        }
        let mut h = start;
        loop {
            if self.face[h] == NONE {
                self.vertex_halfedge[v] = h;
                return;
            }
            h = self.next[h ^ 1];
            if h == start {
                return;
            }
        }
    }

    /// Splits edge `e` at `point`: a new vertex on it, joined to the corner across in each of
    /// its faces. The new vertex comes back; the edges that are new are the last ones, three
    /// of them, or two if `e` lies on a boundary, the first of them being the other half of
    /// `e`.
    pub fn split_edge(&mut self, e: usize, point: Vector3<f64>) -> usize {
        let v = self.new_vertex(point);
        let h0 = 2 * e;
        let o0 = 2 * e + 1;
        let v2 = self.to_vertex[o0];

        let e1 = self.new_edge(v, v2);
        let t1 = e1 ^ 1;
        let f0 = self.face[h0];
        let f3 = self.face[o0];

        self.vertex_halfedge[v] = h0;
        self.to_vertex[o0] = v;

        if f0 != NONE {
            let h1 = self.next[h0];
            let h2 = self.next[h1];
            let v1 = self.to_vertex[h1];
            let e0 = self.new_edge(v, v1);
            let t0 = e0 ^ 1;
            let f1 = self.new_face();
            self.face_halfedge[f0] = h0;
            self.face_halfedge[f1] = h2;

            self.face[h1] = f0;
            self.face[t0] = f0;
            self.face[h0] = f0;
            self.face[h2] = f1;
            self.face[t1] = f1;
            self.face[e0] = f1;

            self.set_next(h0, h1);
            self.set_next(h1, t0);
            self.set_next(t0, h0);
            self.set_next(e0, h2);
            self.set_next(h2, t1);
            self.set_next(t1, e0);
        } else {
            let before = self.prev[h0];
            self.set_next(before, t1);
            self.set_next(t1, h0);
        }

        if f3 != NONE {
            let o1 = self.next[o0];
            let o2 = self.next[o1];
            let v3 = self.to_vertex[o1];
            let e2 = self.new_edge(v, v3);
            let t2 = e2 ^ 1;
            let f2 = self.new_face();
            self.face_halfedge[f2] = o1;
            self.face_halfedge[f3] = o0;

            self.face[o1] = f2;
            self.face[t2] = f2;
            self.face[e1] = f2;
            self.face[o2] = f3;
            self.face[o0] = f3;
            self.face[e2] = f3;

            self.set_next(e1, o1);
            self.set_next(o1, t2);
            self.set_next(t2, e1);
            self.set_next(o0, e2);
            self.set_next(e2, o2);
            self.set_next(o2, o0);
        } else {
            let after = self.next[o0];
            self.set_next(e1, after);
            self.set_next(o0, e1);
            self.vertex_halfedge[v] = e1;
        }

        if self.vertex_halfedge[v2] == h0 {
            self.vertex_halfedge[v2] = t1;
        }
        v
    }

    /// Whether edge `e` can be turned to join the two corners across it: not on a boundary,
    /// and those corners not joined already.
    pub fn is_flip_ok(&self, e: usize) -> bool {
        if self.is_boundary_edge(e) {
            return false;
        }
        let v0 = self.to_vertex[self.next[2 * e]];
        let v1 = self.to_vertex[self.next[2 * e + 1]];
        v0 != v1 && self.find_halfedge(v0, v1).is_none()
    }

    /// Turns edge `e` to join the two corners across it. Only if [`Self::is_flip_ok`].
    pub fn flip(&mut self, e: usize) {
        let a0 = 2 * e;
        let b0 = 2 * e + 1;
        let a1 = self.next[a0];
        let a2 = self.next[a1];
        let b1 = self.next[b0];
        let b2 = self.next[b1];
        let va0 = self.to_vertex[a0];
        let va1 = self.to_vertex[a1];
        let vb0 = self.to_vertex[b0];
        let vb1 = self.to_vertex[b1];
        let fa = self.face[a0];
        let fb = self.face[b0];

        self.to_vertex[a0] = va1;
        self.to_vertex[b0] = vb1;

        self.set_next(a0, a2);
        self.set_next(a2, b1);
        self.set_next(b1, a0);
        self.set_next(b0, b2);
        self.set_next(b2, a1);
        self.set_next(a1, b0);

        self.face[a1] = fb;
        self.face[b1] = fa;
        self.face_halfedge[fa] = a0;
        self.face_halfedge[fb] = b0;

        if self.vertex_halfedge[va0] == b0 {
            self.vertex_halfedge[va0] = a1;
        }
        if self.vertex_halfedge[vb0] == a0 {
            self.vertex_halfedge[vb0] = b1;
        }
    }

    /// Whether the vertex halfedge `h` leaves can be moved onto the one it points to without
    /// the surface touching itself or folding flat.
    pub fn is_collapse_ok(&self, h: usize) -> bool {
        let o = h ^ 1;
        let v0 = self.to_vertex[o];
        let v1 = self.to_vertex[h];
        let mut left = NONE;
        let mut right = NONE;

        // The two other edges of a face that goes must not both lie on a boundary.
        if self.face[h] != NONE {
            let h1 = self.next[h];
            let h2 = self.next[h1];
            left = self.to_vertex[h1];
            if self.face[h1 ^ 1] == NONE && self.face[h2 ^ 1] == NONE {
                return false;
            }
        }
        if self.face[o] != NONE {
            let h1 = self.next[o];
            let h2 = self.next[h1];
            right = self.to_vertex[h1];
            if self.face[h1 ^ 1] == NONE && self.face[h2 ^ 1] == NONE {
                return false;
            }
        }
        if left == right {
            return false;
        }
        // In a tetrahedron the two faces that are left would lie back to back, a closed
        // surface without volume. (Not a rule of pmp, which makes that collapse.)
        if left != NONE
            && right != NONE
            && self.valence(v0) == 3
            && self.valence(v1) == 3
            && !self.is_boundary_vertex(v0)
            && !self.is_boundary_vertex(v1)
        {
            return false;
        }
        // An edge between two boundary vertices that is not on the boundary would close it.
        if self.is_boundary_vertex(v0)
            && self.is_boundary_vertex(v1)
            && self.face[h] != NONE
            && self.face[o] != NONE
        {
            return false;
        }
        // The two vertices may share no neighbour but the corners across the edge.
        for vv in self.neighbours(v0) {
            if vv != v1 && vv != left && vv != right && self.find_halfedge(vv, v1).is_some() {
                return false;
            }
        }
        true
    }

    /// Moves the vertex halfedge `h` leaves onto the one it points to: the edge and its faces
    /// go. Only if [`Self::is_collapse_ok`]. What is deleted keeps its number until
    /// [`Self::garbage_collection`].
    pub fn collapse(&mut self, h: usize) {
        let h1 = self.prev[h];
        let o = h ^ 1;
        let o1 = self.next[o];
        self.remove_edge(h);
        if self.next[self.next[h1]] == h1 {
            self.remove_loop(h1);
        }
        if self.next[self.next[o1]] == o1 {
            self.remove_loop(o1);
        }
    }

    fn remove_edge(&mut self, h: usize) {
        let hn = self.next[h];
        let hp = self.prev[h];
        let o = h ^ 1;
        let on = self.next[o];
        let op = self.prev[o];
        let fh = self.face[h];
        let fo = self.face[o];
        let vh = self.to_vertex[h];
        let vo = self.to_vertex[o];

        let around: Vec<usize> = self.outgoing(vo).collect();
        for hc in around {
            self.to_vertex[hc ^ 1] = vh;
        }

        self.set_next(hp, hn);
        self.set_next(op, on);
        if fh != NONE {
            self.face_halfedge[fh] = hn;
        }
        if fo != NONE {
            self.face_halfedge[fo] = on;
        }
        if self.vertex_halfedge[vh] == o {
            self.vertex_halfedge[vh] = hn;
        }
        self.adjust_outgoing_halfedge(vh);
        self.vertex_halfedge[vo] = NONE;

        self.vertex_deleted[vo] = true;
        self.edge_deleted[h / 2] = true;
    }

    /// Removes a face that is left with two edges, `h` being one of its halfedges.
    fn remove_loop(&mut self, h: usize) {
        let h0 = h;
        let h1 = self.next[h0];
        let o0 = h0 ^ 1;
        let o1 = h1 ^ 1;
        let v0 = self.to_vertex[h0];
        let v1 = self.to_vertex[h1];
        let fh = self.face[h0];
        let fo = self.face[o0];

        let after = self.next[o0];
        let before = self.prev[o0];
        self.set_next(h1, after);
        self.set_next(before, h1);
        self.face[h1] = fo;

        self.vertex_halfedge[v0] = h1;
        self.adjust_outgoing_halfedge(v0);
        self.vertex_halfedge[v1] = o1;
        self.adjust_outgoing_halfedge(v1);

        if fo != NONE && self.face_halfedge[fo] == o0 {
            self.face_halfedge[fo] = h1;
        }
        if fh != NONE {
            self.face_deleted[fh] = true;
        }
        self.edge_deleted[h0 / 2] = true;
    }

    /// Takes out what was deleted and renumbers the rest, in the order it had.
    pub fn garbage_collection(&mut self) -> Kept {
        let vertices: Vec<usize> = (0..self.points.len())
            .filter(|&v| !self.vertex_deleted[v])
            .collect();
        let edges: Vec<usize> = (0..self.edge_deleted.len())
            .filter(|&e| !self.edge_deleted[e])
            .collect();
        let faces: Vec<usize> = self.faces().collect();

        let mut new_vertex = vec![NONE; self.points.len()];
        for (new, &old) in vertices.iter().enumerate() {
            new_vertex[old] = new;
        }
        let mut new_halfedge = vec![NONE; self.to_vertex.len()];
        for (new, &old) in edges.iter().enumerate() {
            new_halfedge[2 * old] = 2 * new;
            new_halfedge[2 * old + 1] = 2 * new + 1;
        }
        let mut new_face = vec![NONE; self.face_deleted.len()];
        for (new, &old) in faces.iter().enumerate() {
            new_face[old] = new;
        }
        let renamed =
            |index: usize, names: &[usize]| if index == NONE { NONE } else { names[index] };

        let halfedges: Vec<usize> = edges.iter().flat_map(|&e| [2 * e, 2 * e + 1]).collect();
        self.points = vertices.iter().map(|&v| self.points[v]).collect();
        self.vertex_halfedge = vertices
            .iter()
            .map(|&v| renamed(self.vertex_halfedge[v], &new_halfedge))
            .collect();
        let to_vertex = halfedges
            .iter()
            .map(|&h| new_vertex[self.to_vertex[h]])
            .collect();
        let face = halfedges
            .iter()
            .map(|&h| renamed(self.face[h], &new_face))
            .collect();
        let next = halfedges
            .iter()
            .map(|&h| new_halfedge[self.next[h]])
            .collect();
        let prev = halfedges
            .iter()
            .map(|&h| new_halfedge[self.prev[h]])
            .collect();
        self.face_halfedge = faces
            .iter()
            .map(|&f| new_halfedge[self.face_halfedge[f]])
            .collect();
        self.to_vertex = to_vertex;
        self.face = face;
        self.next = next;
        self.prev = prev;
        self.vertex_deleted = vec![false; vertices.len()];
        self.edge_deleted = vec![false; edges.len()];
        self.face_deleted = vec![false; faces.len()];
        Kept { vertices, edges }
    }

    /// What is wrong with the connectivity, if anything: every link is checked against the
    /// one that has to mirror it.
    #[cfg(test)]
    pub fn check(&self) -> Result<(), String> {
        for e in 0..self.edge_deleted.len() {
            if self.edge_deleted[e] {
                continue;
            }
            for h in [2 * e, 2 * e + 1] {
                let n = self.next[h];
                if n == NONE || self.edge_deleted[n / 2] {
                    return Err(format!("halfedge {h} has no next"));
                }
                if self.prev[n] != h {
                    return Err(format!("next and prev disagree at halfedge {h}"));
                }
                if self.origin(n) != self.to_vertex[h] {
                    return Err(format!("halfedge {h} and its next do not meet"));
                }
                if self.face[n] != self.face[h] {
                    return Err(format!("halfedge {h} and its next have different faces"));
                }
                if self.vertex_deleted[self.to_vertex[h]] {
                    return Err(format!("halfedge {h} points to a deleted vertex"));
                }
                if self.face[h] != NONE {
                    if self.face_deleted[self.face[h]] {
                        return Err(format!("halfedge {h} has a deleted face"));
                    }
                    if self.next[self.next[n]] != h {
                        return Err(format!("the face of halfedge {h} is not a triangle"));
                    }
                }
                if self.to_vertex[h] == self.origin(h) {
                    return Err(format!("halfedge {h} starts where it ends"));
                }
            }
        }
        for f in self.faces() {
            if self.face[self.face_halfedge[f]] != f {
                return Err(format!("face {f} has a halfedge of another face"));
            }
        }
        let mut leaving = vec![0usize; self.points.len()];
        for e in 0..self.edge_deleted.len() {
            if !self.edge_deleted[e] {
                leaving[self.to_vertex[2 * e]] += 1;
                leaving[self.to_vertex[2 * e + 1]] += 1;
            }
        }
        for (v, &leaving) in leaving.iter().enumerate() {
            if self.vertex_deleted[v] {
                continue;
            }
            let h = self.vertex_halfedge[v];
            if h == NONE {
                if leaving != 0 {
                    return Err(format!("vertex {v} has edges but no halfedge"));
                }
                continue;
            }
            if self.origin(h) != v {
                return Err(format!("the halfedge of vertex {v} does not leave it"));
            }
            if self.valence(v) != leaving {
                return Err(format!("the faces at vertex {v} are not one fan"));
            }
            let on_boundary = self.outgoing(v).any(|h| self.face[h] == NONE);
            if on_boundary && self.face[h] != NONE {
                return Err(format!("vertex {v} does not keep its boundary halfedge"));
            }
        }
        Ok(())
    }
}

/// The halfedges that leave one vertex, counterclockwise.
pub(super) struct Outgoing<'a> {
    mesh: &'a HalfedgeMesh,
    start: usize,
    current: usize,
    done: bool,
}

impl Iterator for Outgoing<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.done {
            return None;
        }
        let h = self.current;
        self.current = self.mesh.prev[h] ^ 1;
        self.done = self.current == self.start;
        Some(h)
    }
}

#[cfg(test)]
mod tests {
    use super::super::repair::tests::{p, tetrahedron, with_copy};
    use super::*;

    /// A flat sheet of `n` x `n` quads, each two triangles, facing up.
    fn sheet(n: usize) -> SurfaceMesh {
        let mut vertices = Vec::new();
        for j in 0..=n {
            for i in 0..=n {
                vertices.push(p(i as f64, j as f64, 0.0));
            }
        }
        let mut faces = Vec::new();
        for j in 0..n {
            for i in 0..n {
                let a = j * (n + 1) + i;
                faces.push([a, a + 1, a + n + 2]);
                faces.push([a, a + n + 2, a + n + 1]);
            }
        }
        SurfaceMesh { vertices, faces }
    }

    fn octahedron() -> SurfaceMesh {
        SurfaceMesh {
            vertices: vec![
                p(1.0, 0.0, 0.0),
                p(-1.0, 0.0, 0.0),
                p(0.0, 1.0, 0.0),
                p(0.0, -1.0, 0.0),
                p(0.0, 0.0, 1.0),
                p(0.0, 0.0, -1.0),
            ],
            faces: vec![
                [0, 2, 4],
                [2, 1, 4],
                [1, 3, 4],
                [3, 0, 4],
                [2, 0, 5],
                [1, 2, 5],
                [3, 1, 5],
                [0, 3, 5],
            ],
        }
    }

    fn n_edges(mesh: &HalfedgeMesh) -> usize {
        (0..mesh.edge_slots())
            .filter(|&e| !mesh.is_edge_deleted(e))
            .count()
    }

    /// Vertices - edges + faces: 2 for a closed surface without handles, 1 for a disc.
    fn euler(mesh: &HalfedgeMesh) -> i64 {
        mesh.vertices().count() as i64 - n_edges(mesh) as i64 + mesh.n_faces() as i64
    }

    #[test]
    fn mesh_comes_back_as_it_went_in() {
        for mesh in [tetrahedron(), octahedron(), sheet(3)] {
            let halfedges = HalfedgeMesh::from_surface(&mesh).unwrap();
            halfedges.check().unwrap();
            let (back, kept) = halfedges.to_surface();
            assert_eq!(back, mesh);
            assert_eq!(kept, (0..mesh.vertices.len()).collect::<Vec<_>>());
        }
    }

    #[test]
    fn closed_mesh_has_no_boundary_and_knows_its_neighbours() {
        let mesh = HalfedgeMesh::from_surface(&octahedron()).unwrap();
        assert_eq!(n_edges(&mesh), 12);
        assert_eq!(euler(&mesh), 2);
        for v in 0..6 {
            assert!(!mesh.is_boundary_vertex(v));
            assert_eq!(mesh.valence(v), 4);
        }
        // Around the top, counterclockwise seen from outside.
        let around: Vec<usize> = mesh.neighbours(4).collect();
        let start = around.iter().position(|&v| v == 0).unwrap();
        let from_zero: Vec<usize> = (0..4).map(|k| around[(start + k) % 4]).collect();
        assert_eq!(from_zero, vec![0, 2, 1, 3]);
        let h = mesh.find_halfedge(0, 2).unwrap();
        assert_eq!((mesh.origin(h), mesh.to_vertex(h)), (0, 2));
        assert_eq!(mesh.to_vertex(mesh.next(h)), 4);
        assert_eq!(mesh.prev(mesh.next(h)), h);
        assert!(mesh.find_halfedge(0, 1).is_none());
        assert!(mesh.find_halfedge(4, 5).is_none());
    }

    #[test]
    fn sheet_has_one_boundary_around_it() {
        let mesh = HalfedgeMesh::from_surface(&sheet(3)).unwrap();
        assert_eq!(euler(&mesh), 1);
        let on_boundary: Vec<usize> = (0..16).filter(|&v| mesh.is_boundary_vertex(v)).collect();
        assert_eq!(on_boundary, vec![0, 1, 2, 3, 4, 7, 8, 11, 12, 13, 14, 15]);
        let boundary_edges = (0..mesh.edge_slots())
            .filter(|&e| mesh.is_boundary_edge(e))
            .count();
        assert_eq!(boundary_edges, 12);
        // Along the boundary from vertex 0 and back, with the sheet on the right.
        let start = mesh.outgoing(0).next().unwrap();
        assert!(mesh.is_boundary_halfedge(start));
        let mut walk = vec![0];
        let mut h = start;
        while mesh.to_vertex(h) != 0 {
            walk.push(mesh.to_vertex(h));
            h = mesh.next(h);
        }
        assert_eq!(walk, vec![0, 4, 8, 12, 13, 14, 15, 11, 7, 3, 2, 1]);
    }

    #[test]
    fn what_is_no_surface_is_refused() {
        let mut fin = tetrahedron();
        fin.vertices.push(p(0.5, -1.0, -1.0));
        fin.faces.push([1, 0, 4]);
        let error = HalfedgeMesh::from_surface(&fin).unwrap_err();
        assert!(error.contains("more than two faces"), "{error}");

        let mut turned = tetrahedron();
        turned.faces[0].reverse();
        let error = HalfedgeMesh::from_surface(&turned).unwrap_err();
        assert!(error.contains("wind against each other"), "{error}");

        // Two tetrahedra with one vertex in common.
        let mut touching = with_copy(&tetrahedron(), p(-1.0, -1.0, -1.0));
        touching.vertices[5] = p(0.0, 0.0, 0.0);
        for face in &mut touching.faces[4..] {
            *face = face.map(|v| if v == 5 { 0 } else { v });
        }
        let error = HalfedgeMesh::from_surface(&touching).unwrap_err();
        assert!(error.contains("more than one fan"), "{error}");

        // Two triangles that meet in one vertex only: two boundaries through it.
        let bow_tie = SurfaceMesh {
            vertices: vec![
                p(0.0, 0.0, 0.0),
                p(1.0, 0.0, 0.0),
                p(1.0, 1.0, 0.0),
                p(-1.0, 0.0, 0.0),
                p(-1.0, -1.0, 0.0),
            ],
            faces: vec![[0, 1, 2], [0, 3, 4]],
        };
        let error = HalfedgeMesh::from_surface(&bow_tie).unwrap_err();
        assert!(error.contains("more than one open boundary"), "{error}");

        let degenerate = SurfaceMesh {
            vertices: tetrahedron().vertices,
            faces: vec![[0, 1, 1]],
        };
        assert!(HalfedgeMesh::from_surface(&degenerate).is_err());
    }

    #[test]
    fn vertex_without_a_face_has_no_edges_and_is_left_out() {
        let mut mesh = tetrahedron();
        mesh.vertices.insert(2, p(9.0, 9.0, 9.0));
        for face in &mut mesh.faces {
            *face = face.map(|v| if v >= 2 { v + 1 } else { v });
        }
        let halfedges = HalfedgeMesh::from_surface(&mesh).unwrap();
        halfedges.check().unwrap();
        assert_eq!(halfedges.valence(2), 0);
        assert!(halfedges.is_boundary_vertex(2));
        assert_eq!(halfedges.vertices().count(), 4);
        let (back, kept) = halfedges.to_surface();
        assert_eq!(back, tetrahedron());
        assert_eq!(kept, vec![0, 1, 3, 4]);
    }

    #[test]
    fn splitting_an_edge_adds_a_vertex_and_a_face_on_each_side() {
        for surface in [octahedron(), sheet(3)] {
            let mut mesh = HalfedgeMesh::from_surface(&surface).unwrap();
            let characteristic = euler(&mesh);
            for e in 0..mesh.edge_slots() {
                let (a, b) = mesh.edge_vertices(e);
                let on_boundary = mesh.is_boundary_edge(e);
                let (faces, edges) = (mesh.n_faces(), mesh.edge_slots());
                let middle = (mesh.points[a] + mesh.points[b]) * 0.5;
                let v = mesh.split_edge(e, middle);
                mesh.check().unwrap();
                assert_eq!(mesh.points[v], middle);
                assert_eq!(mesh.n_faces(), faces + if on_boundary { 1 } else { 2 });
                assert_eq!(mesh.edge_slots(), edges + if on_boundary { 2 } else { 3 });
                assert_eq!(mesh.valence(v), if on_boundary { 3 } else { 4 });
                assert_eq!(mesh.is_boundary_vertex(v), on_boundary);
                // The split edge and the first new one are its two halves.
                let mut halves =
                    [mesh.edge_vertices(e), mesh.edge_vertices(edges)].map(|(s, t)| {
                        if s == v {
                            t
                        } else {
                            assert_eq!(t, v);
                            s
                        }
                    });
                halves.sort_unstable();
                assert_eq!(halves, [a.min(b), a.max(b)]);
                assert_eq!(euler(&mesh), characteristic);
            }
            // The area is what it was.
            let area = |m: &SurfaceMesh| -> f64 {
                m.faces
                    .iter()
                    .map(|f| {
                        let [a, b, c] = f.map(|v| m.vertices[v]);
                        0.5 * (b - a).cross(&(c - a)).norm()
                    })
                    .sum()
            };
            assert!((area(&mesh.to_surface().0) - area(&surface)).abs() < 1e-12);
        }
    }

    #[test]
    fn flipping_an_edge_joins_the_two_corners_across_it() {
        let mut mesh = HalfedgeMesh::from_surface(&sheet(1)).unwrap();
        let diagonal = mesh.find_halfedge(0, 3).unwrap() / 2;
        for e in 0..mesh.edge_slots() {
            assert_eq!(mesh.is_flip_ok(e), e == diagonal);
        }
        mesh.flip(diagonal);
        mesh.check().unwrap();
        assert!(mesh.find_halfedge(0, 3).is_none());
        assert!(mesh.find_halfedge(1, 2).is_some());
        let (flipped, _) = mesh.to_surface();
        // Still two triangles that face up and cover the square.
        assert_eq!(flipped.faces.len(), 2);
        for face in &flipped.faces {
            let [a, b, c] = face.map(|v| flipped.vertices[v]);
            assert!(((b - a).cross(&(c - a)).z - 1.0).abs() < 1e-12);
        }
        // Back again.
        mesh.flip(diagonal);
        mesh.check().unwrap();
        assert!(mesh.find_halfedge(0, 3).is_some());

        // In a tetrahedron the corners across every edge are joined already.
        let closed = HalfedgeMesh::from_surface(&tetrahedron()).unwrap();
        assert!((0..closed.edge_slots()).all(|e| !closed.is_flip_ok(e)));
        // In an octahedron they are not, and every flip leaves a sound mesh.
        for e in 0..12 {
            let mut mesh = HalfedgeMesh::from_surface(&octahedron()).unwrap();
            assert!(mesh.is_flip_ok(e));
            mesh.flip(e);
            mesh.check().unwrap();
            assert_eq!(euler(&mesh), 2);
        }
    }

    #[test]
    fn collapsing_an_edge_takes_a_vertex_and_its_faces_away() {
        // Each halfedge of a sheet and of an octahedron on a fresh mesh.
        for surface in [sheet(3), octahedron()] {
            let fresh = HalfedgeMesh::from_surface(&surface).unwrap();
            let characteristic = euler(&fresh);
            let mut collapsed = 0;
            for h in 0..2 * fresh.edge_slots() {
                let mut mesh = fresh.clone();
                if !mesh.is_collapse_ok(h) {
                    continue;
                }
                let (from, to) = (mesh.origin(h), mesh.to_vertex(h));
                let gone = if mesh.is_boundary_edge(h / 2) { 1 } else { 2 };
                let faces = mesh.n_faces();
                mesh.collapse(h);
                mesh.check().unwrap();
                collapsed += 1;
                assert_eq!(mesh.n_faces(), faces - gone);
                assert_eq!(euler(&mesh), characteristic);
                assert!(mesh.vertices().all(|v| v != from));
                assert!(mesh.vertices().any(|v| v == to));

                let kept = mesh.garbage_collection();
                mesh.check().unwrap();
                assert_eq!(kept.vertices.len(), surface.vertices.len() - 1);
                assert!(!kept.vertices.contains(&from));
                assert_eq!(kept.edges.len(), mesh.edge_slots());
                assert_eq!(euler(&mesh), characteristic);
                // What is left is a surface again.
                let (left, _) = mesh.to_surface();
                HalfedgeMesh::from_surface(&left).unwrap().check().unwrap();
            }
            assert!(collapsed > 0);
        }
    }

    #[test]
    fn collapses_that_would_spoil_the_surface_are_refused() {
        // A tetrahedron has nothing to give: its two faces at an edge would fall onto the
        // other two.
        let closed = HalfedgeMesh::from_surface(&tetrahedron()).unwrap();
        assert!((0..12).all(|h| !closed.is_collapse_ok(h)));
        // On a sheet, an edge through the inside between two boundary vertices would close
        // the boundary to a point there.
        let mesh = HalfedgeMesh::from_surface(&sheet(1)).unwrap();
        let diagonal = mesh.find_halfedge(0, 3).unwrap();
        assert!(!mesh.is_collapse_ok(diagonal));
        assert!(!mesh.is_collapse_ok(diagonal ^ 1));
        // A single triangle cannot lose an edge either.
        let triangle = SurfaceMesh {
            vertices: vec![p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0), p(0.0, 1.0, 0.0)],
            faces: vec![[0, 1, 2]],
        };
        let mesh = HalfedgeMesh::from_surface(&triangle).unwrap();
        assert!((0..6).all(|h| !mesh.is_collapse_ok(h)));
    }

    #[test]
    fn many_changes_in_a_row_leave_a_sound_mesh() {
        // Split everything, then collapse whatever may be collapsed, then flip what may be
        // flipped, with the connectivity checked along the way.
        let mut mesh = HalfedgeMesh::from_surface(&octahedron()).unwrap();
        for _ in 0..2 {
            for e in 0..mesh.edge_slots() {
                let (a, b) = mesh.edge_vertices(e);
                mesh.split_edge(e, (mesh.points[a] + mesh.points[b]).normalize());
            }
            mesh.check().unwrap();
        }
        assert_eq!(euler(&mesh), 2);
        let before = mesh.vertices().count();
        for h in (0..2 * mesh.edge_slots()).step_by(7) {
            if !mesh.is_edge_deleted(h / 2) && mesh.is_collapse_ok(h) {
                mesh.collapse(h);
                mesh.check().unwrap();
            }
        }
        mesh.garbage_collection();
        mesh.check().unwrap();
        assert!(mesh.vertices().count() < before);
        assert_eq!(euler(&mesh), 2);
        for e in (0..mesh.edge_slots()).step_by(3) {
            if mesh.is_flip_ok(e) {
                mesh.flip(e);
                mesh.check().unwrap();
            }
        }
        assert_eq!(euler(&mesh), 2);
        let (surface, _) = mesh.to_surface();
        HalfedgeMesh::from_surface(&surface)
            .unwrap()
            .check()
            .unwrap();
    }
}
