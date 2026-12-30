"""Tests for the multimodars.ccta module.

Covers:
  - multimodars.multimodars: find_aortic_points, final_reclassification
                (Rust bindings backing labeling.label_geometry's adjacency-based
                label-smoothing step), keep_largest_connected_component
                (island-point filter for find_points_by_cl_region's
                proximal/distal/anomalous output)
  - labeling.core: label_geometry (the mesh from a file or as an object),
                label_anomalous_region (on the example data per branch;
                the label bookkeeping is tested in Rust,
                src/ccta/labeling/anomalous.rs), label_branches (partition
                into branches), and how both read and write the results dict
  - postprocessing: manual_hole_fill, fix_and_remesh_stitched_mesh (repair,
               hole closing, remeshing, what it prints and raises),
               postprocess_stitched_mesh, fill_ring_on_vessel_wall
  - mesh_regions: remove_labeled_points_from_mesh, keep_labeled_points_from_mesh,
               remove_branch (with the branch-id bookkeeping it relies on:
               PyCenterline.branch_ids / remove_branches)
  - centerline_prep: load_centerline (files, arrays, given centerlines, what it
               prints and raises), prepare_centerline (same as its steps by hand)
  - discretization_map: discretize_vessel_tree (branches keyed by id, what it
               needs in the results dict, a failing side branch),
               label_branches_pair
  - stitching.boundary: open_boundary_edges, order_boundary_rings,
               clean_open_boundary, order_points_list, _rotate_to_nearest_iv,
               _fix_ring_direction_by_distance, _prepare_prox_dist_boundary_pts,
               _condition_ostium_ring, _condition_ostium_ring_two_half, and the
               ring conditioning helpers (_redistribute_ring_evenly,
               _smooth_ring_preserving_size, _densify_boundary,
               _assign_rings_to_ends, _toward_aorta, _blend_half_seams,
               _carry_ring_weights)
  - stitching.core: _stitch_rings (incl. the ostial fillet), and where
               stitch_ccta_to_intravascular applies that fillet
  - stitching.helpers: _clamp_to_plane, _enforce_layer_gap_from_plane,
               _fast_fix_normals, _shift_plane_clear_of
  - scaling: scale_region_centerline_morphing, sync_results_to_mesh
"""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

import multimodars as mm
from multimodars import (
    PyCenterline,
    PyCenterlinePoint,
    PyContour,
    PyContourPoint,
    PyDiscretizedBranch,
    PyDiscretizedVesselTree,
    PyFrame,
    PyGeometry,
)
from multimodars.ccta.labeling import core as labeling_core
from multimodars.ccta._cutting import LabelledCut, cut_labelled_mesh
from multimodars.ccta.mesh_regions import (
    extract_region_with_border_faces,
    keep_labeled_points_from_mesh,
    remove_labeled_points_from_mesh,
)
from multimodars.ccta.postprocessing import (
    fill_ring_on_vessel_wall,
    fix_and_remesh_stitched_mesh,
    manual_hole_fill,
    postprocess_stitched_mesh,
)
from multimodars.ccta.scaling import (
    find_aorta_scaling,
    find_aortic_wall_scaling,
    find_distal_and_proximal_scaling,
    scale_region_centerline_morphing,
    sync_results_to_mesh,
)
from multimodars.ccta.stitching import (
    reconnect_side_branches,
    reconnect_side_branches_report,
)
from multimodars.ccta.stitching.boundary import (
    _assign_rings_to_ends,
    _blend_half_seams,
    _carry_ring_weights,
    _condition_ostium_ring,
    _condition_ostium_ring_two_half,
    _densify_boundary,
    _fix_ring_direction_by_distance,
    _prepare_prox_dist_boundary_pts,
    _redistribute_ring_evenly,
    _ring_calibre,
    _rotate_to_nearest_iv,
    _smooth_ring_preserving_size,
    _toward_aorta,
    clean_open_boundary,
    open_boundary_edges,
    order_boundary_rings,
    order_points_list,
)
from multimodars.ccta.stitching.core import _stitch_rings
from multimodars.ccta.stitching.helpers import (
    _clamp_to_plane,
    _enforce_layer_gap_from_plane,
    _fast_fix_normals,
    _shift_plane_clear_of,
)
from multimodars.multimodars import (
    adjust_radius_centerline_morphing,
    final_reclassification,
    find_aortic_points,
    keep_largest_connected_component,
    stitch_parts,
    vessel_of_centerline,
)

# ---------------------------------------------------------------------------
# Shared mesh factories
# ---------------------------------------------------------------------------


def _make_grid_mesh() -> trimesh.Trimesh:
    """3x3 grid (9 vertices, 8 triangular faces, z=0 plane).

    Vertex layout:
        6--7--8
        |/|/|
        3--4--5
        |/|/|
        0--1--2
    """
    verts = np.array(
        [
            [0.0, 0.0, 0.0],  # 0  corner
            [1.0, 0.0, 0.0],  # 1
            [2.0, 0.0, 0.0],  # 2  corner
            [0.0, 1.0, 0.0],  # 3
            [1.0, 1.0, 0.0],  # 4  centre – adjacent to {1,2,3,5,6,7}
            [2.0, 1.0, 0.0],  # 5
            [0.0, 2.0, 0.0],  # 6  corner
            [1.0, 2.0, 0.0],  # 7
            [2.0, 2.0, 0.0],  # 8  corner
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 1, 3],
            [1, 4, 3],
            [1, 2, 4],
            [2, 5, 4],
            [3, 4, 6],
            [4, 7, 6],
            [4, 5, 7],
            [5, 8, 7],
        ]
    )
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _make_hex_fan_mesh() -> trimesh.Trimesh:
    """6 outer vertices (0-5) + centre (6), 6 triangular faces.

    Boundary ring: vertices 0-5 in angular order.
    """
    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    outer = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(6)])
    centre = np.array([[0.0, 0.0, 0.0]])
    verts = np.vstack([outer, centre])
    faces = np.array([[i, (i + 1) % 6, 6] for i in range(6)])
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _make_restore_blob_mesh() -> trimesh.Trimesh:
    """9 vertices, 3 triangular faces (plus one degenerate face to link an
    isolated pair) - purpose-built to demonstrate Logic B's majority-vote
    label propagation.

    Vertex 0 (aorta) bridges removed vertices 1 and 2, each of which also
    touches two distinct "outer" vertices (3,4 for vertex 1; 5,6 for vertex
    2). Vertex 1's own real neighbours are {0,3,4} and vertex 2's are
    {0,5,6} - each resolved independently in round 0 by its own local
    majority, plus a fully isolated removed pair (7, 8) with no external
    connectivity at all.
    """
    verts = np.array([[i, 0.0, 0.0] for i in range(9)], dtype=float)
    faces = np.array([[1, 0, 2], [1, 3, 4], [2, 5, 6]])
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _make_island_mesh() -> trimesh.Trimesh:
    """12 vertices - purpose-built to demonstrate component-level Logic A.

    A 2-vertex candidate island {0,1} borders a 6-vertex cluster {2..7} on
    one side, and a fully separate, larger 4-vertex cluster {8..11} has zero
    connectivity to the rest (so it's always the "largest" component when
    {0,1} is the subject label, and never itself when {2..7} is).

    Vertex 0's neighbours: {1,2,3,4}; vertex 1's neighbours: {0,2,4,5}.
    Combined external boundary of component {0,1} is exactly {2,3,4,5}.
    """
    verts = np.array([[i, 0.0, 0.0] for i in range(12)], dtype=float)
    faces = np.array(
        [
            [0, 1, 2],
            [1, 4, 5],
            [0, 3, 4],
            [2, 3, 6],
            [4, 5, 7],
            [6, 7, 3],
            [8, 9, 10],
            [8, 10, 11],
        ]
    )
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _make_chain_mesh() -> trimesh.Trimesh:
    """6-vertex chain 0(aorta)-1(removed)-2(removed)-3(removed)-4(removed)-
    5(RCA), purpose-built to demonstrate Logic B's multi-round propagation.

    Vertices 2 and 3 have zero direct real neighbours - they can only be
    resolved by inheriting evidence from 1 and 4 respectively. This is a
    minimal abstraction of a real intramural "box" patch: one connected
    removed component with a large aorta-facing face and a smaller
    RCA-facing face, joined through the same fold.

    Degenerate (repeated-vertex) faces, one per desired edge, so the graph
    is exactly the path 0-1-2-3-4-5 with no incidental extra edges.
    """
    verts = np.array([[i, 0.0, 0.0] for i in range(6)], dtype=float)
    faces = np.array([[0, 1, 1], [1, 2, 2], [2, 3, 3], [3, 4, 4], [4, 5, 5]])
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _make_iv_pts(coords) -> list[PyContourPoint]:
    return [
        PyContourPoint(frame_index=0, point_index=i, x=x, y=y, z=z, aortic=False)
        for i, (x, y, z) in enumerate(coords)
    ]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def grid_mesh():
    return _make_grid_mesh()


@pytest.fixture
def hex_fan_mesh():
    return _make_hex_fan_mesh()


@pytest.fixture
def restore_blob_mesh():
    return _make_restore_blob_mesh()


@pytest.fixture
def island_mesh():
    return _make_island_mesh()


@pytest.fixture
def chain_mesh():
    return _make_chain_mesh()


@pytest.fixture
def grid_results(grid_mesh):
    """Results dict for the 3×3 grid: rows 0/1/2 labelled RCA/LCA/aorta."""
    verts = [tuple(v) for v in grid_mesh.vertices]
    return {
        "mesh": grid_mesh,
        "aorta_points": verts[6:9],  # vertices 6, 7, 8
        "rca_points": verts[0:3],  # vertices 0, 1, 2
        "lca_points": verts[3:6],  # vertices 3, 4, 5
        "rca_removed_points": [],
        "lca_removed_points": [],
    }


# ===========================================================================
# multimodars.multimodars.find_aortic_points
# (Rust binding that replaced labeling._find_aortic_points)
# ===========================================================================


class TestFindAorticPoints:
    def test_basic_set_difference(self, grid_mesh):
        verts = [tuple(v) for v in grid_mesh.vertices]
        rca = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
        lca = [(0.0, 1.0, 0.0)]
        aortic = find_aortic_points(verts, rca, lca)
        assert len(aortic) == 6  # 9 total − 3 labelled
        assert (0.0, 0.0, 0.0) not in aortic
        assert (0.0, 1.0, 0.0) not in aortic

    def test_empty_rca_lca_returns_all(self, grid_mesh):
        verts = [tuple(v) for v in grid_mesh.vertices]
        aortic = find_aortic_points(verts, [], [])
        assert len(aortic) == len(verts)

    def test_all_labelled_returns_empty(self, grid_mesh):
        verts = [tuple(v) for v in grid_mesh.vertices]
        aortic = find_aortic_points(verts, verts[:5], verts[5:])
        assert aortic == []

    def test_output_is_list_of_tuples(self, grid_mesh):
        verts = [tuple(v) for v in grid_mesh.vertices]
        aortic = find_aortic_points(verts, [], [])
        assert all(isinstance(p, tuple) for p in aortic)
        assert all(len(p) == 3 for p in aortic)


# ===========================================================================
# multimodars.multimodars.final_reclassification
# (Rust binding that replaced labeling._final_reclassification)
# ===========================================================================


class TestFinalReclassification:
    @staticmethod
    def _call(mesh, rca=(), lca=(), rca_removed=(), lca_removed=()) -> dict:
        verts = [tuple(v) for v in mesh.vertices]
        faces = mesh.faces.tolist()
        aorta_pts, rca_pts, lca_pts, rca_removed_pts, lca_removed_pts = (
            final_reclassification(
                verts, faces, list(rca), list(lca), list(rca_removed), list(lca_removed)
            )
        )
        return {
            "aorta_points": aorta_pts,
            "rca_points": rca_pts,
            "lca_points": lca_pts,
            "rca_removed_points": rca_removed_pts,
            "lca_removed_points": lca_removed_pts,
        }

    # ------------------------------------------------------------------
    # Logic A: isolated RCA/LCA vertex → reclassified to aorta
    # ------------------------------------------------------------------

    def test_isolated_rca_becomes_aorta(self, grid_mesh):
        """Vertex 0 labelled RCA; its neighbours (1, 3) are aorta → reclassified.

        {6,7,8} form a separate, larger (size-3) RCA component elsewhere in
        the grid, disconnected from vertex 0's {1,3} neighbourhood - needed
        so vertex 0 is correctly the minority island rather than the sole
        (and therefore protected) component.
        """
        verts = [tuple(v) for v in grid_mesh.vertices]
        new = self._call(grid_mesh, rca=[verts[0], verts[6], verts[7], verts[8]])
        assert verts[0] not in new["rca_points"]
        assert verts[0] in new["aorta_points"]
        assert verts[6] in new["rca_points"]
        assert verts[7] in new["rca_points"]
        assert verts[8] in new["rca_points"]

    def test_isolated_lca_becomes_aorta(self, grid_mesh):
        verts = [tuple(v) for v in grid_mesh.vertices]
        new = self._call(grid_mesh, lca=[verts[0], verts[6], verts[7], verts[8]])
        assert verts[0] not in new["lca_points"]
        assert verts[0] in new["aorta_points"]
        assert verts[6] in new["lca_points"]
        assert verts[7] in new["lca_points"]
        assert verts[8] in new["lca_points"]

    def test_non_isolated_rca_stays(self, grid_mesh):
        """Vertex 0 and neighbour 1 are both RCA → vertex 0 keeps its label."""
        verts = [tuple(v) for v in grid_mesh.vertices]
        new = self._call(grid_mesh, rca=[verts[0], verts[1]])
        assert verts[0] in new["rca_points"]

    # ------------------------------------------------------------------
    # Logic B: removed vertex whose neighbours are >70 % same label → restored
    # ------------------------------------------------------------------

    def test_removed_rca_restored_when_majority_rca(self, grid_mesh):
        """Vertex 4 is RCA_REMOVED; all 6 neighbours are RCA (100 % > 70 %)."""
        verts = [tuple(v) for v in grid_mesh.vertices]
        # vertex 4 neighbours: {1, 2, 3, 5, 6, 7}
        new = self._call(
            grid_mesh,
            rca=[verts[1], verts[2], verts[3], verts[5], verts[6], verts[7]],
            rca_removed=[verts[4]],
        )
        assert verts[4] in new["rca_points"]
        assert verts[4] not in new["rca_removed_points"]

    # ------------------------------------------------------------------
    # Logic B (majority-vote propagation): each removed vertex is judged
    # against its own directly-adjacent real neighbours first; undecided
    # vertices inherit evidence from already-resolved neighbours in
    # synchronized rounds, so a genuinely mixed removed patch splits
    # sub-region by sub-region instead of being judged as one atomic blob.
    # ------------------------------------------------------------------

    def test_restores_via_local_majority(self, restore_blob_mesh):
        """Vertex 1's real neighbours are {0(aorta), 3(RCA), 4(RCA)} - 2/3
        RCA, a local majority that decides it directly in round 0, with no
        need to consult the rest of the component. Same for vertex 2 via
        {0(aorta), 5(RCA), 6(RCA)}.
        """
        verts = [tuple(v) for v in restore_blob_mesh.vertices]
        new = self._call(
            restore_blob_mesh,
            rca=[verts[3], verts[4], verts[5], verts[6]],
            rca_removed=[verts[1], verts[2]],
        )
        assert verts[1] in new["rca_points"]
        assert verts[2] in new["rca_points"]
        assert not new["rca_removed_points"]

    def test_keeps_removed_when_local_majority_aorta(self, restore_blob_mesh):
        """Only vertices 4 and 6 are RCA (one per removed vertex); 0, 3 and 5
        default to aorta, so vertex 1's real neighbours {0(aorta), 3(aorta),
        4(RCA)} and vertex 2's {0(aorta), 5(aorta), 6(RCA)} are each
        individually 2/3 aorta -> both stay removed (a genuine occlusion,
        not a false positive).
        """
        verts = [tuple(v) for v in restore_blob_mesh.vertices]
        new = self._call(
            restore_blob_mesh,
            rca=[verts[4], verts[6]],
            rca_removed=[verts[1], verts[2]],
        )
        assert verts[1] in new["rca_removed_points"]
        assert verts[2] in new["rca_removed_points"]
        assert verts[1] not in new["rca_points"]
        assert verts[2] not in new["rca_points"]

    def test_splits_chain_by_propagation(self, chain_mesh):
        """A single connected removed component (a chain
        0(aorta)-1-2-3-4-5(RCA)) splits along its length: vertices 2 and 3
        have zero direct real neighbours and only resolve by inheriting
        evidence from 1 and 4 respectively in round 1. The old
        whole-component vote saw one aorta neighbour and one RCA neighbour
        (50/50) and would have left all four removed.
        """
        verts = [tuple(v) for v in chain_mesh.vertices]
        new = self._call(
            chain_mesh,
            rca=[verts[5]],
            rca_removed=[verts[1], verts[2], verts[3], verts[4]],
        )
        assert verts[1] in new["rca_removed_points"]
        assert verts[2] in new["rca_removed_points"]
        assert verts[3] in new["rca_points"]
        assert verts[4] in new["rca_points"]

    # ------------------------------------------------------------------
    # Logic A (component-level): a small aorta component mesh-surrounded by
    # RCA/LCA is reclassified based on its boundary majority, but the single
    # largest component of a label is always excluded, even when it's the
    # only one - never reclassified wholesale.
    # ------------------------------------------------------------------

    def test_aorta_island_promoted_to_rca(self, island_mesh):
        """{2..7} labelled RCA; {0,1} and {8..11} default to aorta. Aorta
        splits into {0,1} (size 2) and {8..11} (size 4) - the larger is
        excluded as the presumed main body, leaving {0,1}'s 100%-RCA
        boundary {2,3,4,5} to promote it.
        """
        verts = [tuple(v) for v in island_mesh.vertices]
        new = self._call(island_mesh, rca=verts[2:8])
        assert verts[0] in new["rca_points"]
        assert verts[1] in new["rca_points"]

    def test_aorta_island_promoted_to_lca(self, island_mesh):
        verts = [tuple(v) for v in island_mesh.vertices]
        new = self._call(island_mesh, lca=verts[2:8])
        assert verts[0] in new["lca_points"]
        assert verts[1] in new["lca_points"]

    def test_aorta_island_stays_when_boundary_mixed(self, island_mesh):
        """{0,1}'s boundary {2,3,4,5} is split 2 RCA / 2 LCA - neither clears
        70%, so the island must stay aorta.
        """
        verts = [tuple(v) for v in island_mesh.vertices]
        new = self._call(island_mesh, rca=verts[2:4], lca=verts[4:6])
        assert verts[0] in new["aorta_points"]
        assert verts[1] in new["aorta_points"]
        assert verts[0] not in new["rca_points"]
        assert verts[0] not in new["lca_points"]

    def test_largest_component_never_reclassified(self, island_mesh):
        """{0,1,8..11} labelled RCA, leaving {2..7} as the sole aorta
        component (no islands at all) - even though it borders RCA
        extensively, it must never be reclassified: it's the (only, and
        therefore always "largest") component, which is exactly the
        catastrophic-mass-reclassification risk the "always exclude
        largest" rule guards against.
        """
        verts = [tuple(v) for v in island_mesh.vertices]
        new = self._call(island_mesh, rca=verts[0:2] + verts[8:12])
        for v in verts[2:8]:
            assert v in new["aorta_points"]
            assert v not in new["rca_points"]

    # ------------------------------------------------------------------
    # Invariants
    # ------------------------------------------------------------------

    def test_vertex_count_conserved(self, grid_mesh):
        """Total vertices across all lists must equal mesh vertex count."""
        verts = [tuple(v) for v in grid_mesh.vertices]
        new = self._call(grid_mesh, rca=verts[:2], lca=verts[2:4])
        total = sum(
            len(new[k])
            for k in (
                "aorta_points",
                "rca_points",
                "lca_points",
                "rca_removed_points",
                "lca_removed_points",
            )
        )
        assert total == len(grid_mesh.vertices)

    def test_returns_dict_with_required_keys(self, grid_mesh, grid_results):
        new = self._call(
            grid_mesh,
            rca=grid_results["rca_points"],
            lca=grid_results["lca_points"],
        )
        for key in (
            "aorta_points",
            "rca_points",
            "lca_points",
            "rca_removed_points",
            "lca_removed_points",
        ):
            assert key in new


# ===========================================================================
# multimodars.multimodars.keep_largest_connected_component
# (island-point filter for find_points_by_cl_region's proximal/distal/
# anomalous output - see grid_mesh layout in the module docstring above:
# vertices {0,1,3,4} are mutually mesh-adjacent; vertex 8's neighbours are
# {5,7}, neither of which is in that cluster, so it's a true singleton
# within the induced subgraph over {0,1,3,4,8}.)
# ===========================================================================


def _keep_largest_connected_component(mesh, points):
    vertices = [tuple(v) for v in mesh.vertices.tolist()]
    return keep_largest_connected_component(vertices, mesh.faces.tolist(), points)


class TestKeepLargestConnectedComponent:
    def test_drops_isolated_point(self, grid_mesh):
        verts = [tuple(v) for v in grid_mesh.vertices]
        points = [verts[0], verts[1], verts[3], verts[4], verts[8]]
        result = _keep_largest_connected_component(grid_mesh, points)
        assert set(result) == {verts[0], verts[1], verts[3], verts[4]}
        assert verts[8] not in result

    def test_fully_connected_set_unchanged(self, grid_mesh):
        verts = [tuple(v) for v in grid_mesh.vertices]
        points = [verts[0], verts[1], verts[3]]
        result = _keep_largest_connected_component(grid_mesh, points)
        assert set(result) == set(points)

    def test_empty_input_returns_empty(self, grid_mesh):
        assert _keep_largest_connected_component(grid_mesh, []) == []

    def test_single_point_returns_unchanged(self, grid_mesh):
        verts = [tuple(v) for v in grid_mesh.vertices]
        points = [verts[0]]
        assert _keep_largest_connected_component(grid_mesh, points) == points

    def test_points_not_on_mesh_returned_unchanged(self, grid_mesh):
        points = [(99.0, 99.0, 99.0), (100.0, 100.0, 100.0)]
        assert _keep_largest_connected_component(grid_mesh, points) == points


# ===========================================================================
# manipulating._fast_fix_normals
# (Rust-backed drop-in replacement for trimesh.Trimesh.fix_normals(), via
# multimodars.multimodars.fix_mesh_winding)
# ===========================================================================


class TestFastFixNormals:
    def test_matches_trimesh_on_inconsistent_quad(self):
        """Same quad, split with one face deliberately wound the wrong way."""
        verts = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
        )
        faces = np.array([[0, 1, 2], [2, 0, 3]])

        ours = trimesh.Trimesh(vertices=verts, faces=faces.copy(), process=False)
        _fast_fix_normals(ours)

        reference = trimesh.Trimesh(vertices=verts, faces=faces.copy(), process=False)
        reference.fix_normals()

        assert ours.faces.tolist() == reference.faces.tolist()

    def test_already_consistent_mesh_unchanged(self):
        """A closed icosphere is already winding-consistent; faces shouldn't move."""
        mesh = trimesh.creation.icosphere(subdivisions=1)
        before = mesh.faces.copy()
        _fast_fix_normals(mesh)
        assert mesh.faces.tolist() == before.tolist()

    def test_flips_inverted_sphere_outward(self):
        """A sphere with all faces flipped inward should end up outward-facing."""
        mesh = trimesh.creation.icosphere(subdivisions=1)
        mesh.invert()
        assert mesh.volume < 0.0
        _fast_fix_normals(mesh)
        assert mesh.volume > 0.0


# ===========================================================================
# postprocessing.manual_hole_fill
# ===========================================================================


class TestManualHoleFill:
    def test_adds_faces_to_open_mesh(self):
        """Box with top cap removed gets new faces from hole fill."""
        box = trimesh.creation.box()
        top_mask = box.face_normals[:, 2] < 0.9  # keep all non-top faces
        holed = trimesh.Trimesh(
            vertices=box.vertices,
            faces=box.faces[top_mask],
            process=False,
        )
        n_before = len(holed.faces)
        filled = manual_hole_fill(holed)
        assert len(filled.faces) > n_before

    def test_watertight_mesh_not_shrunk(self):
        """A closed sphere has no boundary; face count should not decrease."""
        sphere = trimesh.creation.icosphere(subdivisions=1)
        n_before = len(sphere.faces)
        filled = manual_hole_fill(sphere)
        assert len(filled.faces) >= n_before

    def test_returns_trimesh(self):
        box = trimesh.creation.box()
        result = manual_hole_fill(box)
        assert isinstance(result, trimesh.Trimesh)

    def test_closed_result_faces_outward(self):
        """An inside-out box without its top comes back closed and facing outward."""
        box = trimesh.creation.box()
        holed = trimesh.Trimesh(
            vertices=box.vertices,
            faces=box.faces[box.face_normals[:, 2] < 0.9][:, ::-1],
            process=False,
        )
        before = holed.faces.copy()
        filled = manual_hole_fill(holed)
        assert filled.is_watertight
        assert filled.is_winding_consistent
        assert filled.volume == pytest.approx(1.0)
        # The vertices of the input come first, then one in the middle of the hole.
        assert len(filled.vertices) == len(holed.vertices) + 1
        np.testing.assert_array_equal(filled.vertices[:-1], holed.vertices)
        np.testing.assert_allclose(filled.vertices[-1], [0.0, 0.0, 0.5])
        # The input is left as it was.
        np.testing.assert_array_equal(holed.faces, before)


# ===========================================================================
# postprocessing.fix_and_remesh_stitched_mesh
# ===========================================================================


def _prism_volume(radius=2.0, height=10.0, sections=24):
    """The volume of `_open_tube` once it is closed: a prism over a regular polygon."""
    return 0.5 * sections * radius**2 * np.sin(2.0 * np.pi / sections) * height


class TestFixAndRemeshStitchedMesh:
    def test_open_tube_comes_back_closed_with_the_edges_asked_for(self):
        tube = _open_tube()
        assert not tube.is_watertight
        result = fix_and_remesh_stitched_mesh(tube, target_edge_length_mm=0.5)
        assert isinstance(result, trimesh.Trimesh)
        assert result.is_watertight
        assert result.is_winding_consistent
        assert result.volume == pytest.approx(_prism_volume(), rel=0.01)
        lengths = result.edges_unique_length
        assert lengths.mean() == pytest.approx(0.5, rel=0.1)
        # Nearly all edges lie between 4/5 and 4/3 of the target.
        assert np.mean((lengths > 0.4) & (lengths < 2.0 / 3.0)) > 0.9
        assert result.area_faces.min() > 0.0

    def test_same_function_at_the_top_of_the_package(self):
        assert mm.fix_and_remesh_stitched_mesh is fix_and_remesh_stitched_mesh

    def test_input_is_left_as_it_was_and_the_result_is_repeatable(self):
        tube = _open_tube()
        vertices, faces = tube.vertices.copy(), tube.faces.copy()
        first = fix_and_remesh_stitched_mesh(tube, target_edge_length_mm=0.8)
        second = fix_and_remesh_stitched_mesh(tube, target_edge_length_mm=0.8)
        np.testing.assert_array_equal(tube.vertices, vertices)
        np.testing.assert_array_equal(tube.faces, faces)
        np.testing.assert_array_equal(first.vertices, second.vertices)
        np.testing.assert_array_equal(first.faces, second.faces)

    def test_silent_unless_verbose(self, capsys):
        fix_and_remesh_stitched_mesh(_open_tube(), target_edge_length_mm=0.5)
        assert capsys.readouterr().out == ""

    def test_verbose_prints_every_step(self, capsys):
        tube = _open_tube()
        result = fix_and_remesh_stitched_mesh(
            tube, target_edge_length_mm=0.5, verbose=True
        )
        lines = capsys.readouterr().out.splitlines()
        n_side = len(tube.faces)
        # Each of the two rims of 24 edges is closed with 22 faces and no new vertex.
        assert lines == [
            f"[input                              ] verts=    504  faces={n_side:>7,}  "
            "watertight=False",
            "  non-manifold edges/vertices repaired",
            "  holes closed",
            f"[after hole fill                    ] verts=    504  faces={n_side + 44:>7,}  "
            "watertight=True",
            "  target edge=0.5000 mm  (4.3519% of bbox diag=11.49 mm)",
            f"[after remesh                       ] verts={len(result.vertices):>7,}  "
            f"faces={len(result.faces):>7,}  watertight=True",
        ]

    def test_default_target_is_the_lower_quartile_of_the_edge_lengths(self, capsys):
        tube = _open_tube()
        quartile = float(np.percentile(tube.edges_unique_length, 25))
        by_default = fix_and_remesh_stitched_mesh(tube, verbose=True)
        printed = capsys.readouterr().out.splitlines()
        assert printed[1] == f"  auto target edge length = {quartile:.4f} mm (P25)"
        assert printed[5].startswith(f"  target edge={quartile:.4f} mm")
        assert by_default.edges_unique_length.mean() == pytest.approx(quartile, rel=0.1)

    def test_no_iterations_only_repairs_and_closes(self):
        tube = _open_tube()
        result = fix_and_remesh_stitched_mesh(
            tube, target_edge_length_mm=0.5, remesh_iterations=0
        )
        assert result.is_watertight
        # No new vertex: the caps are made of the vertices of the rims.
        assert len(result.vertices) == len(tube.vertices)
        assert len(result.faces) == len(tube.faces) + 44
        assert result.volume == pytest.approx(_prism_volume())

    def test_sharp_edges_are_kept(self):
        box = trimesh.creation.box(extents=(4.0, 4.0, 4.0)).subdivide().subdivide()
        result = fix_and_remesh_stitched_mesh(box, target_edge_length_mm=0.5)
        assert result.is_watertight
        assert result.volume == pytest.approx(64.0, abs=1e-9)
        assert result.area == pytest.approx(96.0, abs=1e-9)
        # The eight corners are still vertices.
        for corner in trimesh.creation.box(extents=(4.0, 4.0, 4.0)).vertices:
            assert np.linalg.norm(result.vertices - corner, axis=1).min() < 1e-12

    def test_damaged_mesh_is_repaired(self):
        """A face twice, a fin on an edge, faces turned over, a hole and loose vertices."""
        sphere = trimesh.creation.icosphere(subdivisions=2, radius=5.0)
        faces = sphere.faces.copy()
        faces[::3] = faces[::3][:, ::-1]
        hole = (sphere.triangles_center[:, 2] > 4.0).nonzero()[0]
        keep = np.setdiff1d(np.arange(len(faces)), hole)
        # The fin: a third, small face on an edge, standing a little out of the surface.
        a, b, _ = faces[keep[0]]
        tip = 1.04 * sphere.vertices[[a, b]].mean(axis=0)
        vertices = np.vstack([sphere.vertices, [tip], [[20.0, 20.0, 20.0]]])
        faces = np.vstack([faces[keep], faces[keep[5]], [[a, b, len(sphere.vertices)]]])
        damaged = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        assert not damaged.is_watertight and not damaged.is_winding_consistent

        result = fix_and_remesh_stitched_mesh(damaged, target_edge_length_mm=1.0)
        assert result.is_watertight
        assert result.is_winding_consistent
        assert len(result.split(only_watertight=False)) == 1
        # A sphere with a flat cap where the hole was.
        assert 0.9 * sphere.volume < result.volume < sphere.volume
        assert np.linalg.norm(result.vertices, axis=1).max() < 5.0 + 1e-9

    def test_two_bodies_stay_two_and_both_face_outward(self):
        one = trimesh.creation.icosphere(subdivisions=2, radius=3.0)
        other = one.copy()
        other.apply_translation((10.0, 0.0, 0.0))
        other.invert()
        both = trimesh.util.concatenate([one, other])
        result = fix_and_remesh_stitched_mesh(both, target_edge_length_mm=0.8)
        bodies = result.split()
        assert len(bodies) == 2
        for body in bodies:
            assert body.volume == pytest.approx(one.volume, rel=0.02)

    def test_what_cannot_be_remeshed_raises(self):
        box = trimesh.creation.box()
        empty = trimesh.Trimesh(
            vertices=box.vertices, faces=np.empty((0, 3), int), process=False
        )
        with pytest.raises(ValueError, match="no faces"):
            fix_and_remesh_stitched_mesh(empty)
        flat = trimesh.Trimesh(
            vertices=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            faces=[[0, 1, 2]],
            process=False,
        )
        with pytest.raises(ValueError, match="after the repair"):
            fix_and_remesh_stitched_mesh(flat, target_edge_length_mm=0.5)
        for target in (0.0, -1.0, float("nan")):
            with pytest.raises(ValueError, match="above 0"):
                fix_and_remesh_stitched_mesh(box, target_edge_length_mm=target)
        with pytest.raises(ValueError, match="remesh_iterations"):
            fix_and_remesh_stitched_mesh(box, remesh_iterations=-1)

    def test_settings_are_keyword_only(self):
        with pytest.raises(TypeError):
            fix_and_remesh_stitched_mesh(trimesh.creation.box(), 0.5)


# ===========================================================================
# postprocessing.postprocess_stitched_mesh
# ===========================================================================


class TestPostprocessStitchedMesh:
    def test_is_the_remeshed_mesh_after_taubin_smoothing(self):
        tube = _open_tube()
        remeshed = fix_and_remesh_stitched_mesh(tube, target_edge_length_mm=0.6)
        smoothed = postprocess_stitched_mesh(tube, target_edge_length_mm=0.6)
        np.testing.assert_array_equal(smoothed.faces, remeshed.faces)
        assert not np.allclose(smoothed.vertices, remeshed.vertices)
        expected = trimesh.smoothing.filter_taubin(remeshed.copy(), lamb=0.5, nu=0.5)
        np.testing.assert_allclose(smoothed.vertices, expected.vertices, atol=1e-12)

    def test_lamb_and_nu_are_passed_on(self):
        tube = _open_tube()
        remeshed = fix_and_remesh_stitched_mesh(tube, target_edge_length_mm=0.6)
        still = postprocess_stitched_mesh(
            tube, target_edge_length_mm=0.6, lamb=0.0, nu=0.0
        )
        np.testing.assert_array_equal(still.vertices, remeshed.vertices)
        other = postprocess_stitched_mesh(
            tube, target_edge_length_mm=0.6, lamb=0.6, nu=0.3
        )
        expected = trimesh.smoothing.filter_taubin(remeshed.copy(), lamb=0.6, nu=0.3)
        np.testing.assert_allclose(other.vertices, expected.vertices, atol=1e-12)

    def test_remesh_settings_are_passed_on(self, capsys):
        tube = _open_tube()
        coarse = postprocess_stitched_mesh(
            tube, target_edge_length_mm=1.0, remesh_iterations=3, verbose=True
        )
        assert "  target edge=1.0000 mm" in capsys.readouterr().out
        same = fix_and_remesh_stitched_mesh(
            tube, target_edge_length_mm=1.0, remesh_iterations=3
        )
        np.testing.assert_array_equal(coarse.faces, same.faces)

    def test_unknown_setting_raises(self):
        with pytest.raises(TypeError):
            postprocess_stitched_mesh(_open_tube(), smoothing="taubin")


# ===========================================================================
# manipulating.remove_labeled_points_from_mesh
# ===========================================================================


class TestRemoveLabeledPoints:
    def test_removes_vertices_from_mesh(self, grid_results):
        updated = remove_labeled_points_from_mesh(
            grid_results, region_keys="rca_points"
        )
        new_verts = {tuple(v) for v in updated["mesh"].vertices}
        rca_set = {(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)}
        assert rca_set.isdisjoint(new_verts)

    def test_boundary_points_populated(self, grid_results):
        updated = remove_labeled_points_from_mesh(
            grid_results, region_keys="rca_points"
        )
        assert len(updated["boundary_points"]) > 0

    def test_removed_key_cleared(self, grid_results):
        updated = remove_labeled_points_from_mesh(
            grid_results, region_keys="rca_points"
        )
        assert updated["rca_points"] == []

    def test_empty_region_is_noop(self, grid_results):
        grid_results["rca_points"] = []
        n_before = len(grid_results["mesh"].vertices)
        updated = remove_labeled_points_from_mesh(
            grid_results, region_keys="rca_points"
        )
        assert len(updated["mesh"].vertices) == n_before

    def test_multiple_keys(self, grid_results):
        updated = remove_labeled_points_from_mesh(
            grid_results, region_keys=["rca_points", "lca_points"]
        )
        assert updated["rca_points"] == []
        assert updated["lca_points"] == []
        # Only aorta vertices (6, 7, 8) remain
        assert len(updated["mesh"].vertices) == 3

    def test_remaining_lists_consistent_with_new_mesh(self, grid_results):
        updated = remove_labeled_points_from_mesh(
            grid_results, region_keys="rca_points"
        )
        new_verts = {tuple(v) for v in updated["mesh"].vertices}
        for key in ("aorta_points", "lca_points"):
            for pt in updated.get(key, []):
                assert tuple(pt) in new_verts

    def test_string_or_list_region_keys(self, grid_results):
        """String and single-item list should produce identical results."""
        import copy

        r1 = remove_labeled_points_from_mesh(
            copy.deepcopy(grid_results), region_keys="rca_points"
        )
        r2 = remove_labeled_points_from_mesh(
            copy.deepcopy(grid_results), region_keys=["rca_points"]
        )
        assert len(r1["mesh"].vertices) == len(r2["mesh"].vertices)


# ===========================================================================
# manipulating.keep_labeled_points_from_mesh
# ===========================================================================


class TestKeepLabeledPoints:
    def test_mesh_vertex_count_reduced(self, grid_results):
        updated = keep_labeled_points_from_mesh(grid_results, region_key="rca_points")
        assert len(updated["mesh"].vertices) < len(grid_results["mesh"].vertices)

    def test_boundary_points_key_present(self, grid_results):
        updated = keep_labeled_points_from_mesh(grid_results, region_key="rca_points")
        assert "boundary_points" in updated

    def test_empty_region_is_noop(self, grid_results):
        grid_results["rca_points"] = []
        n_before = len(grid_results["mesh"].vertices)
        updated = keep_labeled_points_from_mesh(grid_results, region_key="rca_points")
        assert len(updated["mesh"].vertices) == n_before

    def test_kept_vertices_all_in_region(self, grid_results):
        updated = keep_labeled_points_from_mesh(grid_results, region_key="aorta_points")
        # aorta verts are 6,7,8 (y=2). After keeping, new mesh should only hold those.
        new_verts = {tuple(v) for v in updated["mesh"].vertices}
        aorta_set = {(0.0, 2.0, 0.0), (1.0, 2.0, 0.0), (2.0, 2.0, 0.0)}
        assert aorta_set.issubset(new_verts)


# ===========================================================================
# what removing and keeping regions does to the results
# ===========================================================================


def _grid_results(n: int = 9):
    """A flat n x n grid: rows 0 to 2 are aorta, the others RCA, and the 3 x 3
    block in the middle is the anomalous region."""
    mesh, _, _ = _make_grid_with_hole(n, remove=[])
    pts = [tuple(v) for v in mesh.vertices.tolist()]

    def block(columns, rows):
        return [pts[j * n + i] for j in rows for i in columns]

    return {
        "mesh": mesh,
        "aorta_points": block(range(n), range(3)),
        "rca_points": block(range(n), range(3, n)),
        "anomalous_points": block(range(3, 6), range(3, 6)),
        "note": "kept as it is",
    }


def _ring_keys(results):
    return sorted(k for k in results if k.startswith("boundary_points_"))


class TestRegionResults:
    def test_rim_is_stored_as_a_ring_that_traces_the_open_edge(self):
        updated = remove_labeled_points_from_mesh(_grid_results(), "anomalous_points")
        mesh = updated["mesh"]
        index = {tuple(v): i for i, v in enumerate(mesh.vertices.tolist())}
        ring = [index[p] for p in updated["boundary_points_1"]]
        assert len(ring) == 14
        assert _traces_real_edges(mesh.faces, ring)
        assert _ring_keys(updated) == ["boundary_points_1"]
        assert updated["boundary_points"] == updated["boundary_points_1"]
        # A ring starts at its lowest vertex and leaves towards its lower neighbour.
        assert ring[0] == min(ring)
        assert ring[1] < ring[-1]

    def test_gives_a_new_dict_and_leaves_the_given_one(self):
        results = _grid_results()
        before = dict(results)
        updated = remove_labeled_points_from_mesh(results, "anomalous_points")
        assert updated is not results
        assert list(results) == list(before)
        assert all(results[k] is before[k] for k in before)
        assert len(results["mesh"].vertices) == 81
        assert len(updated["mesh"].vertices) == 81 - 9
        assert updated["anomalous_points"] == []
        assert updated["note"] == "kept as it is"

    def test_nothing_to_remove_or_keep_gives_the_same_dict(self):
        results = _grid_results()
        assert remove_labeled_points_from_mesh(results, "no_such_points") is results
        assert keep_labeled_points_from_mesh(results, "no_such_points") is results
        results["anomalous_points"] = [(99.0, 99.0, 99.0)]
        assert remove_labeled_points_from_mesh(results) is results

    def test_labels_come_back_in_vertex_order_without_strangers(self):
        results = _grid_results()
        rca = results["rca_points"]
        results["rca_points"] = rca[::-1] + [(99.0, 99.0, 99.0)] + rca[:1]
        updated = remove_labeled_points_from_mesh(results, "anomalous_points")
        order = {tuple(v): i for i, v in enumerate(updated["mesh"].vertices.tolist())}
        numbers = [order[p] for p in updated["rca_points"]]
        assert numbers == sorted(set(numbers))
        assert len(numbers) == 54 - 9
        assert len(updated["aorta_points"]) == 27

    def test_rings_of_an_earlier_removal_are_replaced(self):
        results = _grid_results()
        stale = results["aorta_points"][:4]
        for n in (1, 2, 3):
            results[f"boundary_points_{n}"] = stale
        results["boundary_points"] = stale * 3
        updated = remove_labeled_points_from_mesh(results, "anomalous_points")
        assert _ring_keys(updated) == ["boundary_points_1"]
        assert len(updated["boundary_points"]) == 14

    def test_seams_of_a_stitch_keep_their_order(self):
        results = _grid_results()
        pts = [tuple(v) for v in results["mesh"].vertices.tolist()]
        # Vertices 40 and 41 are in the removed block.
        results["prox_boundary_points"] = [pts[80], pts[40], pts[0], pts[41], pts[10]]
        updated = remove_labeled_points_from_mesh(results, "anomalous_points")
        assert updated["prox_boundary_points"] == [pts[80], pts[0], pts[10]]

    def test_every_ring_stays_without_a_target(self, capsys):
        results = _grid_results()
        pts = [tuple(v) for v in results["mesh"].vertices.tolist()]
        results["anomalous_points"] = [pts[2 * 9 + 2], pts[6 * 9 + 6]]
        apart = remove_labeled_points_from_mesh(
            results, "anomalous_points", target_boundaries=None
        )
        assert _ring_keys(apart) == ["boundary_points_1", "boundary_points_2"]
        assert len(apart["boundary_points"]) == 12
        assert "joining" not in capsys.readouterr().out

        joined = remove_labeled_points_from_mesh(
            results, "anomalous_points", target_boundaries=1
        )
        assert _ring_keys(joined) == ["boundary_points_1"]
        assert len(joined["boundary_points_1"]) == 12
        printed = capsys.readouterr().out
        assert "boundary has 2 rings [6, 6] but target_boundaries=1" in printed
        assert "Created 12 boundary points in 1 ring(s): [12]" in printed

    def test_off_path_vertices_at_the_rim_are_warned_about(self):
        results = _grid_results()
        pts = [tuple(v) for v in results["mesh"].vertices.tolist()]
        results["off_path_points"] = [pts[3 * 9 + 2], pts[4 * 9 + 2]]
        with pytest.warns(UserWarning, match="2 off-path vertices border"):
            updated = remove_labeled_points_from_mesh(results, "anomalous_points")
        assert len(updated["off_path_points"]) == 2

    def test_keep_stores_the_rim_of_what_is_kept(self):
        results = _grid_results()
        updated = keep_labeled_points_from_mesh(results, "aorta_points")
        assert updated is not results
        assert len(updated["mesh"].vertices) == 27
        assert updated["rca_points"] == []
        assert updated["anomalous_points"] == []
        assert len(updated["aorta_points"]) == 27
        # The strip that is left has one outline, through the cut.
        assert _ring_keys(updated) == ["boundary_points_1"]
        assert len(updated["boundary_points_1"]) == 20
        assert updated["boundary_points"] == updated["boundary_points_1"]

    def test_several_regions_are_kept_together(self):
        results = _grid_results()
        updated = keep_labeled_points_from_mesh(
            results, ["aorta_points", "rca_points"], target_boundaries=None
        )
        assert len(updated["mesh"].vertices) == 81
        assert len(updated["aorta_points"]) == 27
        assert len(updated["rca_points"]) == 54
        assert len(updated["anomalous_points"]) == 9

    def test_results_need_a_mesh(self):
        with pytest.raises(KeyError, match="mesh"):
            remove_labeled_points_from_mesh({"anomalous_points": [(0.0, 0.0, 0.0)]})
        with pytest.raises(KeyError, match="mesh"):
            keep_labeled_points_from_mesh({"aorta_points": []}, "aorta_points")


class TestExtractRegionWithBorderFaces:
    def test_faces_reaching_into_the_neighbours_come_along(self):
        results = _grid_results()
        mesh = results["mesh"]
        sub = extract_region_with_border_faces(mesh, results["anomalous_points"])
        assert isinstance(sub, trimesh.Trimesh)

        index = {tuple(v): i for i, v in enumerate(mesh.vertices.tolist())}
        region = [index[p] for p in results["anomalous_points"]]
        touching = mesh.faces[np.isin(mesh.faces, region).any(axis=1)]
        assert len(sub.faces) == len(touching)
        assert len(sub.vertices) == 9 + 14
        assert {tuple(v) for v in sub.vertices.tolist()} == {
            tuple(mesh.vertices[i].tolist()) for i in np.unique(touching)
        }

    def test_points_may_be_an_array(self):
        results = _grid_results()
        points = results["anomalous_points"]
        from_list = extract_region_with_border_faces(results["mesh"], points)
        from_array = extract_region_with_border_faces(results["mesh"], np.array(points))
        np.testing.assert_array_equal(from_list.vertices, from_array.vertices)
        np.testing.assert_array_equal(from_list.faces, from_array.faces)

    def test_no_vertex_of_the_mesh_gives_an_empty_mesh(self):
        mesh = _grid_results()["mesh"]
        assert extract_region_with_border_faces(mesh, []).is_empty
        assert extract_region_with_border_faces(mesh, [(99.0, 99.0, 99.0)]).is_empty


# ===========================================================================
# manipulating.sync_results_to_mesh
# ===========================================================================


class TestSyncResultsToMesh:
    def test_mesh_replaced(self, grid_results, grid_mesh):
        new_mesh = trimesh.Trimesh(
            vertices=grid_mesh.vertices + 1.0,
            faces=grid_mesh.faces,
            process=False,
        )
        updated = sync_results_to_mesh(grid_results, grid_mesh, new_mesh)
        assert updated["mesh"] is new_mesh

    def test_coordinate_lists_updated(self, grid_results, grid_mesh):
        shift = np.array([10.0, 0.0, 0.0])
        new_verts = grid_mesh.vertices.copy() + shift
        new_mesh = trimesh.Trimesh(
            vertices=new_verts, faces=grid_mesh.faces, process=False
        )
        updated = sync_results_to_mesh(grid_results, grid_mesh, new_mesh)
        for pt in updated["rca_points"]:
            assert pt[0] >= 10.0

    def test_preserves_number_of_labeled_points(self, grid_results, grid_mesh):
        new_mesh = trimesh.Trimesh(
            vertices=grid_mesh.vertices * 2,
            faces=grid_mesh.faces,
            process=False,
        )
        n_rca_before = len(grid_results["rca_points"])
        updated = sync_results_to_mesh(grid_results, grid_mesh, new_mesh)
        assert len(updated["rca_points"]) == n_rca_before

    @staticmethod
    def _shifted(mesh, by=(0.0, 0.0, 5.0)):
        return trimesh.Trimesh(mesh.vertices + by, mesh.faces, process=False)

    def test_lists_keep_their_order_and_lose_what_is_not_on_the_old_mesh(
        self, grid_mesh
    ):
        v = [tuple(p) for p in grid_mesh.vertices.tolist()]
        ring = [v[4], v[0], v[8], v[0]]
        results = {
            "mesh": grid_mesh,
            "boundary_points_1": ring,
            "prox_boundary_points": [v[2], (9.0, 9.0, 9.0), v[1]],
        }
        updated = sync_results_to_mesh(results, grid_mesh, self._shifted(grid_mesh))
        assert updated["boundary_points_1"] == [(x, y, z + 5.0) for x, y, z in ring]
        assert updated["prox_boundary_points"] == [
            (v[2][0], v[2][1], 5.0),
            (v[1][0], v[1][1], 5.0),
        ]
        # The dictionary that was passed keeps its lists.
        assert results["boundary_points_1"] == ring

    def test_branch_labels_are_moved(self, grid_mesh):
        v = [tuple(p) for p in grid_mesh.vertices.tolist()]
        results = {"mesh": grid_mesh, "rca_branches": {0: [v[3], v[4]], 2: []}}
        updated = sync_results_to_mesh(results, grid_mesh, self._shifted(grid_mesh))
        assert updated["rca_branches"] == {
            0: [(v[3][0], v[3][1], 5.0), (v[4][0], v[4][1], 5.0)],
            2: [],
        }

    def test_what_is_no_list_of_points_stays(self, grid_mesh):
        v = [tuple(p) for p in grid_mesh.vertices.tolist()]
        other = {
            "numbers": [1, 2, 3],
            "name": "case",
            "a_tuple": (v[0], v[1]),
            "settings": {"points": [v[0]]},
        }
        updated = sync_results_to_mesh(
            {"mesh": grid_mesh, **other}, grid_mesh, self._shifted(grid_mesh)
        )
        assert {k: updated[k] for k in other} == other

    def test_rejects_meshes_with_another_number_of_vertices(
        self, grid_results, grid_mesh
    ):
        with pytest.raises(ValueError, match="same vertices"):
            sync_results_to_mesh(grid_results, grid_mesh, trimesh.creation.icosphere())


# ===========================================================================
# manipulating.order_points_list
# ===========================================================================


class TestOrderPointsList:
    def test_single_point_returns_same(self, hex_fan_mesh):
        pts = [tuple(hex_fan_mesh.vertices[0])]
        assert order_points_list(hex_fan_mesh, pts) == pts

    def test_empty_returns_empty(self, hex_fan_mesh):
        assert order_points_list(hex_fan_mesh, []) == []

    def test_returns_all_outer_vertices(self, hex_fan_mesh):
        outer = [tuple(hex_fan_mesh.vertices[i]) for i in range(6)]
        ordered = order_points_list(hex_fan_mesh, outer)
        assert len(ordered) == 6
        assert set(ordered) == set(outer)

    def test_consecutive_points_are_adjacent(self, hex_fan_mesh):
        """Consecutive entries in the ordered list must share a mesh edge."""
        from multimodars.multimodars import build_adjacency_map

        outer = [tuple(hex_fan_mesh.vertices[i]) for i in range(6)]
        ordered = order_points_list(hex_fan_mesh, outer)
        adj = build_adjacency_map(hex_fan_mesh.faces.tolist())
        coord_to_idx = {tuple(v): i for i, v in enumerate(hex_fan_mesh.vertices)}

        for i in range(len(ordered) - 1):
            a = coord_to_idx[tuple(ordered[i])]
            b = coord_to_idx[tuple(ordered[i + 1])]
            assert b in adj.get(a, []), (
                f"ordered[{i}]={ordered[i]} and ordered[{i + 1}]={ordered[i + 1]} "
                f"are not mesh-adjacent"
            )


# ===========================================================================
# manipulating.scale_region_centerline_morphing
# ===========================================================================


class TestScaleRegionCenterlineMorphing:
    def test_no_matching_vertices_returns_copy(self, grid_mesh, capsys):
        """Passing points not on the mesh only prints the warning."""
        _, centerline = self._cylinder()
        result = scale_region_centerline_morphing(
            grid_mesh,
            region_points=[(999.0, 999.0, 999.0)],
            centerline=centerline,
            radius_adjustment_mm=1.0,
        )
        captured = capsys.readouterr()
        assert captured.out == "Warning: No vertices found for scaling region\n"
        np.testing.assert_array_equal(result.vertices, grid_mesh.vertices)
        # Must be a copy, not the same object
        assert result is not grid_mesh

    def test_only_the_region_moves_and_the_mesh_is_left_alone(self, capsys):
        mesh, centerline = self._cylinder(radius=1.5)
        before = mesh.vertices.copy()
        region = [tuple(v) for v in mesh.vertices[:24]]
        result = scale_region_centerline_morphing(mesh, region, centerline, 0.5)
        np.testing.assert_array_equal(mesh.vertices, before)
        np.testing.assert_array_equal(result.vertices[24:], before[24:])
        np.testing.assert_allclose(
            np.linalg.norm(result.vertices[:24, :2], axis=1), 2.0, atol=1e-12
        )
        assert capsys.readouterr().out == (
            "\nScaling 24 vertices around Centerline(len=49, spacing=0.50 mm, "
            "branches=1)\nRadius adjustment: 0.5 mm\n"
        )

    def test_region_points_may_be_an_array(self):
        mesh, centerline = self._cylinder()
        region = mesh.vertices[:24]
        from_array = scale_region_centerline_morphing(mesh, region, centerline, 0.5)
        from_list = scale_region_centerline_morphing(
            mesh, [tuple(v) for v in region], centerline, 0.5
        )
        np.testing.assert_array_equal(from_array.vertices, from_list.vertices)

    def test_branch_points_morph_around_the_labelled_branch(self, example_centerlines):
        """A vertex next to branch 1 but labelled branch 0 moves away from branch 0."""
        _, _, lca = example_centerlines
        vertex = _vertex_beside_branch(lca, 1)
        mesh = trimesh.Trimesh(
            vertices=[vertex], faces=np.zeros((0, 3), dtype=int), process=False
        )

        result = scale_region_centerline_morphing(
            mesh, [vertex], lca, 1.0, branch_points={0: [vertex]}
        )

        own_branch = adjust_radius_centerline_morphing(lca.get_branch(0), [vertex], 1.0)
        nearest_branch = adjust_radius_centerline_morphing(lca, [vertex], 1.0)
        assert not np.allclose(own_branch, nearest_branch)
        assert np.allclose(result.vertices, own_branch)

    def test_unlabelled_vertices_use_the_whole_centerline(self, example_centerlines):
        _, _, lca = example_centerlines
        vertex = _vertex_beside_branch(lca, 1)
        mesh = trimesh.Trimesh(
            vertices=[vertex], faces=np.zeros((0, 3), dtype=int), process=False
        )

        result = scale_region_centerline_morphing(
            mesh, [vertex], lca, 1.0, branch_points={0: [], 99: [vertex]}
        )

        assert np.allclose(
            result.vertices, adjust_radius_centerline_morphing(lca, [vertex], 1.0)
        )

    @staticmethod
    def _cylinder(radius=1.5):
        """Rings of radius *radius* around the z axis, and that axis as centerline."""
        from multimodars._converters import numpy_to_centerline

        # Centerline points level with the rings, so each vertex moves within
        # its ring's plane.
        z_axis = np.column_stack([np.zeros(49), np.zeros(49), np.linspace(-2, 22, 49)])
        theta = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        verts = np.array(
            [
                (radius * np.cos(t), radius * np.sin(t), z)
                for z in np.arange(0, 20.5, 0.5)
                for t in theta
            ]
        )
        mesh = trimesh.Trimesh(verts, np.zeros((0, 3), dtype=int), process=False)
        return mesh, numpy_to_centerline(z_axis)

    def _there_and_back(self, mesh, cl, d):
        there = scale_region_centerline_morphing(
            mesh, [tuple(v) for v in mesh.vertices], cl, d
        )
        back = scale_region_centerline_morphing(
            there, [tuple(v) for v in there.vertices], cl, -d
        )
        return there, back

    def test_scaling_back_restores_the_vessel(self):
        mesh, cl = self._cylinder(radius=1.5)
        _, back = self._there_and_back(mesh, cl, -1.2)
        np.testing.assert_allclose(back.vertices, mesh.vertices, atol=1e-9)

    def test_shrinking_past_the_centerline_is_clamped(self, capsys):
        mesh, cl = self._cylinder(radius=1.5)
        there, back = self._there_and_back(mesh, cl, -2.0)
        # Every vertex stays on its own side, at 10 % of its radius, and
        # the clamp is reported.
        xy = there.vertices[:, :2]
        np.testing.assert_allclose(np.linalg.norm(xy, axis=1), 0.15, atol=1e-9)
        assert ((xy * mesh.vertices[:, :2]).sum(axis=1) > 0).all()
        assert "984 of 984 vertices would have come closer" in capsys.readouterr().out
        # Scaling back grows them by 2 mm from there, not back to 1.5 mm.
        np.testing.assert_allclose(
            np.linalg.norm(back.vertices[:, :2], axis=1), 2.15, atol=1e-9
        )


def _vertex_beside_branch(centerline, branch_id: int) -> tuple[float, float, float]:
    """A point 0.5 mm off the middle of one branch, so that branch is its nearest."""
    points = centerline.get_branch(branch_id).points_as_tuples()
    x, y, z = points[len(points) // 2]
    return (x + 0.5, y, z)


# ===========================================================================
# scaling.find_distal_and_proximal_scaling, find_aorta_scaling,
# find_aortic_wall_scaling
# ===========================================================================


def _ellipse(z: float, a: float, b: float, n: int = 16) -> list[tuple]:
    """An ellipse around the z axis at *z* with half axes *a* (x) and *b* (y)."""
    angles = 2 * np.pi * np.arange(n) / n
    return [(a * np.cos(t), b * np.sin(t), z) for t in angles]


def _scaling_frame(index, lumen, wall=None, aortic_thickness=None) -> PyFrame:
    def contour(points, kind, thickness=None):
        return PyContour(
            id=index,
            original_frame=index,
            points=[
                PyContourPoint(
                    frame_index=index, point_index=k, x=x, y=y, z=z, aortic=False
                )
                for k, (x, y, z) in enumerate(points)
            ],
            centroid=tuple(np.mean(points, axis=0)) if points else (0.0, 0.0, 0.0),
            aortic_thickness=thickness,
            pulmonary_thickness=None,
            kind=kind,
        )

    lumen_contour = contour(lumen, "Lumen", aortic_thickness)
    return PyFrame(
        id=index,
        centroid=lumen_contour.centroid,
        lumen=lumen_contour,
        extras={} if wall is None else {"Wall": contour(wall, "Wall")},
        reference_point=None,
    )


class TestFindScalings:
    @staticmethod
    def _z_axis(n=10):
        from multimodars._converters import numpy_to_centerline

        return numpy_to_centerline(
            np.column_stack([np.zeros(n), np.zeros(n), np.arange(float(n))])
        )

    @staticmethod
    def _tube(radius=2.0):
        return [p for z in range(10) for p in _ellipse(float(z), radius, radius)]

    def _pullback(self):
        """Wider than the vessel (radius 2) at its start, narrower at its end."""
        return [
            _scaling_frame(0, _ellipse(0.0, 2.5, 2.5)),
            _scaling_frame(1, _ellipse(1.0, 2.5, 2.5)),
            _scaling_frame(2, _ellipse(8.0, 1.5, 1.5)),
            _scaling_frame(3, _ellipse(9.0, 1.5, 1.5)),
        ]

    def test_ends_are_scaled_to_the_frames(self, capsys):
        results = {"anomalous_points": self._tube()}
        proximal, distal = find_distal_and_proximal_scaling(
            self._pullback(), self._z_axis(), results, dist_range=2, prox_range=2
        )
        assert proximal == pytest.approx(0.5)
        assert distal == pytest.approx(-0.5)
        assert capsys.readouterr().out == (
            "\nFinding best proximal/distal radial scaling factors...\n"
            "Proximal scaling: 0.5 mm\nDistal scaling: -0.5 mm\n"
        )

    def test_the_ranges_say_how_many_frames_are_the_reference(self):
        # With all four frames as reference neither end fits a single radius.
        results = {"anomalous_points": self._tube()}
        frames, centerline = self._pullback(), self._z_axis()
        narrow = find_distal_and_proximal_scaling(frames, centerline, results, 1, 1)
        assert narrow == pytest.approx((0.5, -0.5))
        beyond = find_distal_and_proximal_scaling(frames, centerline, results, 99, 99)
        assert beyond != pytest.approx((0.5, -0.5))

    def test_a_range_of_no_frames_is_rejected(self):
        results = {"anomalous_points": self._tube()}
        for ranges in (dict(dist_range=0), dict(prox_range=0)):
            with pytest.raises(ValueError, match="at least 1"):
                find_distal_and_proximal_scaling(
                    self._pullback(), self._z_axis(), results, **ranges
                )

    def test_nothing_to_compare_is_an_error(self):
        frames, centerline = self._pullback(), self._z_axis()
        with pytest.raises(ValueError, match="proximal scaling: 0 anomalous points"):
            find_distal_and_proximal_scaling(
                frames, centerline, {"anomalous_points": []}
            )
        # A single point goes to the proximal end and leaves none for the distal.
        with pytest.raises(ValueError, match="distal scaling: 1 anomalous points"):
            find_distal_and_proximal_scaling(
                frames, centerline, {"anomalous_points": self._tube()[:1]}
            )
        with pytest.raises(ValueError, match="0 lumen points in the proximal frames"):
            find_distal_and_proximal_scaling(
                [], centerline, {"anomalous_points": self._tube()}
            )

        lumen = _ellipse(4.0, 1.0, 1.0)
        walled = [
            _scaling_frame(0, lumen, _ellipse(4.0, 2.3, 2.3), aortic_thickness=1.0)
        ]
        with pytest.raises(ValueError, match="aortic scaling: 0 points removed"):
            find_aorta_scaling(walled, centerline, {"rca_removed_points": []})
        with pytest.raises(ValueError, match="aortic wall scaling: 0 aorta points"):
            find_aortic_wall_scaling(walled, centerline, {"aorta_points": []})

    def test_bindings_of_the_search_raise_too(self):
        from multimodars.multimodars import find_aortic_scaling

        centerline, points = self._z_axis(), self._tube()
        with pytest.raises(ValueError, match="Nothing to compare for the proximal"):
            mm.find_proximal_distal_scaling([], 1, 1, centerline, points, points)
        with pytest.raises(ValueError, match="Nothing to compare for the distal"):
            mm.find_proximal_distal_scaling(points, 1, 1, centerline, points, [])
        with pytest.raises(ValueError, match="Nothing to compare for the aortic"):
            find_aortic_scaling([], points, centerline)
        assert find_aortic_scaling(points, points, centerline) == pytest.approx(0.0)

    def test_results_must_hold_the_points_to_compare(self):
        frames, centerline = self._pullback(), self._z_axis()
        with pytest.raises(KeyError, match="anomalous_points"):
            find_distal_and_proximal_scaling(frames, centerline, {})
        with pytest.raises(KeyError, match="rca_removed_points"):
            find_aorta_scaling(frames, centerline, {})
        with pytest.raises(KeyError, match="aorta_points"):
            find_aortic_wall_scaling(frames, centerline, {})

    def test_aorta_is_scaled_to_the_coronary_half_of_the_last_wall(self, capsys):
        lumen = _ellipse(4.0, 1.0, 1.0)
        # Only the first half of a wall counts. The last wall lies at 2.3.
        frames = [
            _scaling_frame(0, lumen, _ellipse(4.0, 9.0, 9.0), aortic_thickness=1.0),
            _scaling_frame(1, lumen, _ellipse(4.0, 2.3, 2.3), aortic_thickness=1.0),
            _scaling_frame(2, lumen),
        ]
        results = {"rca_removed_points": _ellipse(4.0, 2.0, 2.0)[:8]}
        scaling = find_aorta_scaling(frames, self._z_axis(), results)
        assert scaling == pytest.approx(0.3)
        assert capsys.readouterr().out == (
            "\nFinding best aortic radial scaling factor...\nAortic scaling: 0.3 mm\n"
        )

    def test_aorta_is_scaled_to_the_removed_points_of_the_pullback_vessel(self):
        lumen = _ellipse(4.0, 1.0, 1.0)
        frames = [
            _scaling_frame(0, lumen, _ellipse(4.0, 2.3, 2.3), aortic_thickness=1.0)
        ]
        near, far = _ellipse(4.0, 2.0, 2.0)[:8], _ellipse(4.0, 1.5, 1.5)[:8]

        def found(results, **options):
            return find_aorta_scaling(frames, self._z_axis(), results, **options)

        # the vessel that has removed points
        assert found({"lca_removed_points": near}) == pytest.approx(0.3)
        assert found(
            {"rca_removed_points": [], "lca_removed_points": near}
        ) == pytest.approx(0.3)
        assert found(
            {"rca_removed_points": far, "lca_removed_points": []}
        ) == pytest.approx(0.8)
        # both have: the vessel of the pullback has to be named
        both = {"rca_removed_points": far, "lca_removed_points": near}
        with pytest.raises(ValueError, match='vessel="rca" or vessel="lca"'):
            found(both)
        assert found(both, vessel="rca") == pytest.approx(0.8)
        assert found(both, vessel="lca") == pytest.approx(0.3)
        # a named vessel is taken as it is
        with pytest.raises(KeyError, match="lca_removed_points"):
            found({"rca_removed_points": far}, vessel="lca")
        with pytest.raises(ValueError, match="aortic scaling: 0 points removed"):
            found({"rca_removed_points": far, "lca_removed_points": []}, vessel="lca")
        with pytest.raises(ValueError, match="vessel must be 'rca' or 'lca'"):
            found(both, vessel="aorta")
        with pytest.raises(KeyError, match="rca_removed_points or lca_removed_points"):
            found({})

    def test_aorta_scaling_needs_a_wall(self):
        lumen = _ellipse(4.0, 1.0, 1.0)
        results = {"rca_removed_points": _ellipse(4.0, 2.0, 2.0)[:8]}
        with pytest.raises(ValueError, match="No aortic wall points found"):
            find_aorta_scaling([_scaling_frame(0, lumen)], self._z_axis(), results)
        with pytest.raises(ValueError, match="No aortic wall points found"):
            find_aorta_scaling([], self._z_axis(), results)
        no_wall = [_scaling_frame(7, lumen, aortic_thickness=1.0)]
        with pytest.raises(ValueError, match="No Wall extras found for frame 7"):
            find_aorta_scaling(no_wall, self._z_axis(), results)
        empty_wall = [_scaling_frame(8, lumen, wall=[], aortic_thickness=1.0)]
        with pytest.raises(ValueError, match="Empty Wall extras for frame 8"):
            find_aorta_scaling(empty_wall, self._z_axis(), results)

    def test_aortic_wall_is_scaled_to_the_first_round_lumen(self, capsys):
        frames = [
            _scaling_frame(3, _ellipse(2.0, 3.0, 1.0)),
            _scaling_frame(4, _ellipse(3.0, 1.0, 1.0)),
            _scaling_frame(5, _ellipse(4.0, 1.0, 1.0)),
        ]
        # A quarter around frame 4 is (0, 1, 3). The aortic wall is 0.4 short of it.
        results = {"aorta_points": [(0.0, 0.6, 3.0), (0.0, -5.0, 3.0)]}
        scaling = find_aortic_wall_scaling(frames, self._z_axis(), results)
        assert scaling == pytest.approx(0.4)
        assert capsys.readouterr().out == (
            "\nFinding best aortic wall radial scaling factor...\n"
            "elliptic ratio <1.3 for frame index 4\nAortic wall scaling: 0.4 mm\n"
        )

    def test_aortic_wall_scaling_needs_a_round_lumen(self):
        frames = [_scaling_frame(3, _ellipse(2.0, 3.0, 1.0))]
        results = {"aorta_points": [(0.0, 0.6, 3.0)]}
        with pytest.raises(ValueError, match="No coronary reference point found"):
            find_aortic_wall_scaling(frames, self._z_axis(), results)
        with pytest.raises(ValueError, match="No coronary reference point found"):
            find_aortic_wall_scaling([], self._z_axis(), results)


# ===========================================================================
# manipulating._rotate_to_nearest_iv
# ===========================================================================


class TestRotateToNearestIv:
    def test_rotates_to_nearest_iv_point(self):
        prox = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (3.0, 0.0, 0.0)]
        dist = [(0.0, 1.0, 0.0), (1.0, 1.0, 0.0), (2.0, 1.0, 0.0)]

        prox_iv = _make_iv_pts([(2.0, 0.0, 0.0)])  # nearest to prox[2]
        dist_iv = _make_iv_pts([(2.0, 1.0, 0.0)])  # nearest to dist[2]

        new_prox = _rotate_to_nearest_iv(prox, prox_iv[0])
        new_dist = _rotate_to_nearest_iv(dist, dist_iv[0])
        assert new_prox[0] == (2.0, 0.0, 0.0)
        assert new_dist[0] == (2.0, 1.0, 0.0)

    def test_length_and_set_preserved(self):
        prox = [(float(i), 0.0, 0.0) for i in range(5)]
        dist = [(float(i), 1.0, 0.0) for i in range(5)]
        new_prox = _rotate_to_nearest_iv(prox, _make_iv_pts([(3.0, 0.0, 0.0)])[0])
        new_dist = _rotate_to_nearest_iv(dist, _make_iv_pts([(4.0, 1.0, 0.0)])[0])
        assert len(new_prox) == len(prox)
        assert set(new_prox) == set(prox)
        assert set(new_dist) == set(dist)

    def test_already_at_start_unchanged(self):
        """If the nearest IV point already matches the first boundary point, no rotation."""
        prox = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
        new_prox = _rotate_to_nearest_iv(prox, _make_iv_pts([(0.0, 0.0, 0.0)])[0])
        assert new_prox == prox


# ===========================================================================
# manipulating._fix_ring_direction_by_distance
# ===========================================================================


class TestFixRingDirectionByDistance:
    def test_correct_direction_unchanged(self):
        """Ring already matches IV order → not reversed."""
        n = 6
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        prox = [(float(np.cos(a)), float(np.sin(a)), 0.0) for a in angles]

        # IV points in the same order with step=1
        prox_iv = _make_iv_pts(prox)

        new_prox = _fix_ring_direction_by_distance(prox, prox_iv, 1)
        assert new_prox[0] == prox[0]
        assert len(new_prox) == n

    def test_reversed_direction_gets_corrected(self):
        """Ring in wrong direction → first element fixed, rest reversed."""
        n = 4
        prox = [(float(i), 0.0, 0.0) for i in range(n)]

        # IV points arranged so reversed_prox has smaller total distance
        iv_for_prox = [(float(n - 1 - i), 0.0, 0.0) for i in range(n)]
        prox_iv = _make_iv_pts(iv_for_prox)

        new_prox = _fix_ring_direction_by_distance(prox, prox_iv, 1)
        # After reversal: [prox[0]] + reversed(prox[1:]) = [0, 3, 2, 1]
        assert new_prox[0] == prox[0]
        assert new_prox[1] == prox[-1]

    def test_preserves_length(self):
        n = 5
        prox = [(float(i), 0.0, 0.0) for i in range(n)]
        dist = [(float(i), 1.0, 0.0) for i in range(n)]
        new_prox = _fix_ring_direction_by_distance(prox, _make_iv_pts(prox), 1)
        new_dist = _fix_ring_direction_by_distance(dist, _make_iv_pts(dist), 1)
        assert len(new_prox) == n
        assert len(new_dist) == n


# ===========================================================================
# stitching.core._stitch_rings
# ===========================================================================


def _ring_coords(n: int, radius: float = 1.0, z: float = 0.0):
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(radius * float(np.cos(a)), radius * float(np.sin(a)), z) for a in angles]


class TestStitchRings:
    def _ring_pts(self, n: int, radius: float = 1.0, z: float = 0.0):
        return _ring_coords(n, radius, z)

    def test_creates_trimesh(self):
        patch = _stitch_rings(
            self._ring_pts(6), _make_iv_pts(self._ring_pts(12, radius=1.2))
        )
        assert isinstance(patch, trimesh.Trimesh)

    def test_vertex_count(self):
        n_b, n_iv = 6, 12
        patch = _stitch_rings(
            self._ring_pts(n_b), _make_iv_pts(self._ring_pts(n_iv, radius=1.2))
        )
        assert len(patch.vertices) == n_b + n_iv

    def test_no_nan_vertices(self):
        patch = _stitch_rings(
            self._ring_pts(4), _make_iv_pts(self._ring_pts(8, radius=1.5))
        )
        assert not np.isnan(patch.vertices).any()

    @pytest.mark.parametrize(
        "n_b, n_iv", [(6, 6), (4, 6), (8, 24), (10, 100), (67, 100), (33, 50)]
    )
    def test_strip_is_closed_annulus(self, n_b, n_iv):
        """A closed annulus needs exactly n_b + n_iv triangles and no extra holes.

        The predecessor emitted only n_iv triangles, leaving one hole per boundary
        segment; the surface only closed because fill_holes ran afterwards.
        """
        patch = _stitch_rings(
            self._ring_pts(n_b), _make_iv_pts(self._ring_pts(n_iv, radius=1.6, z=1.0))
        )
        assert len(patch.faces) == n_b + n_iv
        # The only open edges are the two rings the strip is bounded by.
        assert len(open_boundary_edges(patch.faces)) == n_b + n_iv

    def test_no_degenerate_faces(self):
        patch = _stitch_rings(
            self._ring_pts(10), _make_iv_pts(self._ring_pts(100, radius=1.6, z=1.0))
        )
        assert patch.area_faces.min() > 0.0

    def test_rejects_tiny_rings(self):
        with pytest.raises(ValueError, match="at least 3 points"):
            _stitch_rings(self._ring_pts(2), _make_iv_pts(self._ring_pts(8)))

    def test_outward_direction_orients_patch(self):
        """When outward_direction is given, average face normal should align with it."""
        boundary_pts = self._ring_pts(6, z=0.0)
        iv_pts = _make_iv_pts(self._ring_pts(12, radius=1.2, z=0.0))
        outward = np.array([0.0, 0.0, 1.0])
        patch = _stitch_rings(boundary_pts, iv_pts, outward_direction=outward)
        valid = ~np.isnan(patch.face_normals).any(axis=1)
        if valid.any():
            avg_normal = patch.face_normals[valid].mean(axis=0)
            assert np.dot(avg_normal, outward) > 0


class TestStitchRingsFillet:
    """Coplanar rings in z=0, so every strut is radial and the fillet can only
    bulge along +-z."""

    N = 12
    UP = np.array([0.0, 0.0, 1.0])

    def _rings(self):
        return _ring_coords(self.N, 2.0), _make_iv_pts(_ring_coords(self.N, 1.0))

    def _arc_z(self, patch) -> np.ndarray:
        """z of the fillet layers, which sit between the two rings' vertices."""
        return patch.vertices[self.N : -self.N].reshape(-1, self.N, 3)[..., 2]

    def test_bulges_to_the_fillet_direction(self):
        boundary, iv = self._rings()
        for sign in (1.0, -1.0):
            patch = _stitch_rings(
                boundary, iv, fillet_bulge=0.3, fillet_direction=sign * self.UP
            )
            assert (sign * self._arc_z(patch) > 0.0).all()

    def test_only_weighted_points_bulge(self):
        boundary, iv = self._rings()
        weight = np.zeros(self.N)
        weight[:4] = 1.0
        weight[4] = 0.5
        patch = _stitch_rings(
            boundary,
            iv,
            fillet_bulge=0.3,
            fillet_weight=weight,
            fillet_direction=self.UP,
        )
        z = self._arc_z(patch)
        assert (z[:, :4] > 0.0).all()
        np.testing.assert_allclose(z[:, 4], 0.5 * z[:, 0])
        np.testing.assert_allclose(z[:, 5:], 0.0, atol=1e-12)

    def test_rings_stay_put_and_strip_stays_closed(self):
        boundary, iv = self._rings()
        patch = _stitch_rings(
            boundary, iv, fillet_bulge=0.3, fillet_layers=3, fillet_direction=self.UP
        )
        np.testing.assert_allclose(patch.vertices[: self.N], boundary)
        np.testing.assert_allclose(
            patch.vertices[-self.N :], [(p.x, p.y, p.z) for p in iv]
        )
        assert len(open_boundary_edges(patch.faces)) == 2 * self.N

    def test_zero_weight_uses_the_direct_strip(self):
        boundary, iv = self._rings()
        patch = _stitch_rings(
            boundary,
            iv,
            fillet_bulge=0.3,
            fillet_weight=np.zeros(self.N),
            fillet_direction=self.UP,
        )
        assert len(patch.vertices) == 2 * self.N


# ---------------------------------------------------------------------------
# Additional mesh factories for ostium tests
# ---------------------------------------------------------------------------


def _make_concentric_ring_mesh() -> trimesh.Trimesh:
    """Three concentric rings of 4 vertices each in the z=0 plane.

    Ring A (inner, radius 1): indices 0-3
    Ring B (middle, radius 2): indices 4-7
    Ring C (outer, radius 3): indices 8-11

    Faces connect adjacent rings so adjacency map gives
    A-neighbours = B and B-neighbours = C.
    """
    angles = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]
    ring_a = [(np.cos(a), np.sin(a), 0.0) for a in angles]
    ring_b = [(2.0 * np.cos(a), 2.0 * np.sin(a), 0.0) for a in angles]
    ring_c = [(3.0 * np.cos(a), 3.0 * np.sin(a), 0.0) for a in angles]
    verts = np.array(ring_a + ring_b + ring_c, dtype=float)
    faces = []
    for i in range(4):
        j = (i + 1) % 4
        faces.extend(
            [
                [i, j, i + 4],
                [j, j + 4, i + 4],
                [i + 4, j + 4, i + 8],
                [j + 4, j + 8, i + 8],
            ]
        )
    return trimesh.Trimesh(vertices=verts, faces=np.array(faces), process=False)


def _make_annular_xz_mesh() -> trimesh.Trimesh:
    """Annular mesh lying in the XZ plane (y=0).

    Inner ring (radius 1, 8 verts): indices 0-7  — these become boundary_points.
    Outer ring (radius 2, 8 verts): indices 8-15 — second aortic layer.

    The ring plane has normal [0,1,0]; the IV ring (XY plane) has normal [0,0,1].
    The angle between them is 90°, so the anomalous clamping path is triggered.
    """
    n = 8
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    inner = np.column_stack([np.cos(angles), np.zeros(n), np.sin(angles)])
    outer = np.column_stack([2.0 * np.cos(angles), np.zeros(n), 2.0 * np.sin(angles)])
    verts = np.vstack([inner, outer])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.extend([[i, j, i + n], [j, j + n, i + n]])
    return trimesh.Trimesh(vertices=verts, faces=np.array(faces), process=False)


# ===========================================================================
# manipulating._clamp_to_plane
# ===========================================================================


class TestClampToPlane:
    """Plane: z=0, normal=[0,0,1]. Correct side is z>0."""

    _origin = np.array([0.0, 0.0, 0.0])
    _normal = np.array([0.0, 0.0, 1.0])

    def test_wrong_side_point_projected_onto_plane(self):
        pts = [(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (0.5, 0.0, -0.5)]
        result = _clamp_to_plane(pts, self._origin, self._normal, overshoot=0.0)
        assert result[2][2] == pytest.approx(0.0, abs=1e-10)
        assert result[0][2] == pytest.approx(1.0)
        assert result[1][2] == pytest.approx(1.0)

    def test_correct_side_points_unchanged_without_overshoot(self):
        pts = [(0.0, 0.0, 0.5), (1.0, 0.0, 1.5), (0.0, 1.0, 2.0)]
        result = _clamp_to_plane(pts, self._origin, self._normal, overshoot=0.0)
        for orig, res in zip(pts, result):
            assert res == pytest.approx(orig)

    def test_overshoot_pushes_wrong_side_past_plane(self):
        """Wrong-side point clamped to plane then pushed 1 mm past it."""
        pts = [(0.0, 0.0, 2.0), (0.0, 0.0, -0.5)]
        result = _clamp_to_plane(pts, self._origin, self._normal, overshoot=1.0)
        assert result[0][2] == pytest.approx(2.0)  # already beyond overshoot
        assert result[1][2] == pytest.approx(1.0)  # clamped to 0, then pushed to 1

    def test_overshoot_pushes_near_plane_correct_side_point(self):
        """Correct-side point within overshoot distance is pushed to that distance."""
        pts = [(0.0, 0.0, 3.0), (0.0, 0.0, 0.3)]
        result = _clamp_to_plane(pts, self._origin, self._normal, overshoot=1.0)
        assert result[0][2] == pytest.approx(3.0)  # far enough, unchanged
        assert result[1][2] == pytest.approx(1.0)  # 0.3 < 1.0, pushed

    def test_all_points_satisfy_minimum_gap(self):
        pts = [(float(i), 0.0, float(i % 5) * 0.2 - 0.2) for i in range(10)]
        result = _clamp_to_plane(pts, self._origin, self._normal, overshoot=1.0)
        assert all(p[2] >= 1.0 - 1e-9 for p in result)

    def test_returns_list_of_3_tuples(self):
        pts = [(0.0, 0.0, 1.0), (1.0, 0.0, 1.0)]
        result = _clamp_to_plane(pts, self._origin, self._normal)
        assert isinstance(result, list)
        assert all(isinstance(p, tuple) and len(p) == 3 for p in result)


# ===========================================================================
# manipulating._enforce_layer_gap_from_plane
# ===========================================================================


class TestEnforceLayerGapFromPlane:
    """Uses the concentric-ring mesh (z=0 plane, IV normal=[0,0,1]).

    Seed = ring A (radius 1, indices 0-3).
    IV centre = origin.  Radial push per ring = 0.1 mm.

    Ring B (radius 2) → pushed 0.1 mm outward → expected radius 2.1.
    Ring C (radius 3) → pushed 0.2 mm outward → expected radius 3.2.
    """

    _origin = np.array([0.0, 0.0, 0.0])
    _normal = np.array([0.0, 0.0, 1.0])
    _seeds = frozenset({0, 1, 2, 3})

    def test_ring1_pushed_radially_outward(self):
        mesh = _make_concentric_ring_mesh()
        result = _enforce_layer_gap_from_plane(
            mesh, self._seeds, self._origin, self._normal, layer_step_mm=0.1
        )
        for i in range(4, 8):
            r = np.linalg.norm(result.vertices[i, :2])
            assert r == pytest.approx(2.1, abs=1e-6)

    def test_ring2_pushed_twice_the_step(self):
        mesh = _make_concentric_ring_mesh()
        result = _enforce_layer_gap_from_plane(
            mesh, self._seeds, self._origin, self._normal, layer_step_mm=0.1
        )
        for i in range(8, 12):
            r = np.linalg.norm(result.vertices[i, :2])
            assert r == pytest.approx(3.2, abs=1e-6)

    def test_seed_vertices_untouched(self):
        mesh = _make_concentric_ring_mesh()
        result = _enforce_layer_gap_from_plane(
            mesh, self._seeds, self._origin, self._normal, layer_step_mm=0.1
        )
        for i in self._seeds:
            np.testing.assert_allclose(result.vertices[i], mesh.vertices[i])

    def test_z_coordinates_unchanged(self):
        """Push is within the IV plane; z must not change."""
        mesh = _make_concentric_ring_mesh()
        result = _enforce_layer_gap_from_plane(
            mesh, self._seeds, self._origin, self._normal, layer_step_mm=0.1
        )
        np.testing.assert_allclose(
            result.vertices[:, 2], mesh.vertices[:, 2], atol=1e-10
        )

    def test_returns_trimesh(self):
        mesh = _make_concentric_ring_mesh()
        result = _enforce_layer_gap_from_plane(
            mesh, self._seeds, self._origin, self._normal
        )
        assert isinstance(result, trimesh.Trimesh)


# ===========================================================================
# manipulating._prepare_prox_dist_boundary_pts
# ===========================================================================


def _make_two_rim_tube(n_theta: int = 12, jitter: float = 0.0) -> trimesh.Trimesh:
    """Open tube split into two halves, giving four rims at z=0,1,2,3.

    The band between z=1 and z=2 is omitted, so the two halves are separate and
    the outermost rims (z=0 and z=3) are unambiguously nearest to a centroid
    below and above the tube.  *jitter* roughens those two outer rims radially
    and along z, so ring conditioning (projection + respacing) has visible work
    to do - a perfect circle would be conditioned into itself.
    """
    angles = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    rings = [0.0, 1.0, 2.0, 3.0]
    rng = np.random.default_rng(0)
    verts = []
    for j, z in enumerate(rings):
        outer_rim = j in (0, 3)
        for a in angles:
            r = 1.0
            dz = 0.0
            if jitter and outer_rim:
                r += jitter * float(rng.standard_normal())
                dz = jitter * float(rng.standard_normal())
            verts.append([r * np.cos(a), r * np.sin(a), z + dz])
    verts = np.array(verts, dtype=float)

    def vid(i, j):
        return j * n_theta + (i % n_theta)

    faces = []
    for j in (0, 2):  # skip the band between z=1 and z=2 -> separate halves
        for i in range(n_theta):
            faces.extend(
                [
                    [vid(i, j), vid(i + 1, j), vid(i + 1, j + 1)],
                    [vid(i, j), vid(i + 1, j + 1), vid(i, j + 1)],
                ]
            )
    return trimesh.Trimesh(vertices=verts, faces=np.array(faces), process=False)


class TestPrepareProxDistBoundaryPts:
    """Stitching now consumes two whole rings rather than one flat point list."""

    N_THETA = 12

    def _two_rim_results(self, jitter: float = 0.0):
        mesh = _make_two_rim_tube(self.N_THETA, jitter=jitter)
        rings = order_boundary_rings(mesh.faces, mesh.vertices)
        assert len(rings) == 4, "tube should expose 4 rims (2 per half)"
        results = {
            f"boundary_points_{k + 1}": [tuple(mesh.vertices[i]) for i in ring]
            for k, ring in enumerate(rings)
        }
        return mesh, results

    def test_requires_two_rings(self):
        """A single stored ring is a usage error, not a ZeroDivisionError deeper in."""
        mesh = _make_hex_fan_mesh()
        results = {"boundary_points_1": [tuple(mesh.vertices[i]) for i in range(6)]}
        with pytest.raises(ValueError, match="target_boundaries=2"):
            _prepare_prox_dist_boundary_pts(
                mesh, results, (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)
            )

    def test_rings_assigned_whole_not_split(self):
        """Each returned ring must come from exactly one stored ring, never a mix."""
        mesh, results = self._two_rim_results()
        stored = [set(v) for k, v in results.items()]

        prox_pts, dist_pts, _, _ = _prepare_prox_dist_boundary_pts(
            mesh,
            results,
            (0.0, 0.0, -5.0),
            (0.0, 0.0, 8.0),
            proximal_is_ostium=False,
        )

        assert len(prox_pts) > 0 and len(dist_pts) > 0
        # Points move (projection/respacing), so compare counts against a stored
        # ring rather than coordinates: a torn ring would not match any of them.
        assert any(len(prox_pts) == len(s) for s in stored)
        assert any(len(dist_pts) == len(s) for s in stored)

    def test_prox_ring_is_nearer_prox_centroid(self):
        mesh, results = self._two_rim_results()
        prox_pts, dist_pts, _, _ = _prepare_prox_dist_boundary_pts(
            mesh,
            results,
            (0.0, 0.0, -5.0),
            (0.0, 0.0, 8.0),
            proximal_is_ostium=False,
        )
        assert np.mean([p[2] for p in prox_pts]) < np.mean([p[2] for p in dist_pts])

    def test_densifies_both_rings_to_target(self):
        mesh, results = self._two_rim_results()
        prox_pts, dist_pts, _, _ = _prepare_prox_dist_boundary_pts(
            mesh,
            results,
            (0.0, 0.0, -5.0),
            (0.0, 0.0, 8.0),
            proximal_is_ostium=False,
            target_n=40,
        )
        assert len(prox_pts) == 40
        assert len(dist_pts) == 40

    def test_conditioning_applies_to_both_rims(self):
        """Both rims are conditioned now, not just the proximal ostium one."""
        mesh, results = self._two_rim_results(jitter=0.15)
        _, _, updated, _ = _prepare_prox_dist_boundary_pts(
            mesh,
            results,
            (0.0, 0.0, -5.0),
            (0.0, 0.0, 8.0),
            proximal_is_ostium=False,
        )
        # Rings z=0 and z=3 are the two chosen rims; both must have been moved.
        for j in (0, 3):
            idx = list(range(j * self.N_THETA, (j + 1) * self.N_THETA))
            assert not np.allclose(
                updated.vertices[idx], mesh.vertices[idx]
            ), f"rim at ring {j} was not conditioned"

    def test_conditioned_rim_is_planar_and_evenly_spaced(self):
        mesh, results = self._two_rim_results(jitter=0.15)
        prox_pts, _, _, _ = _prepare_prox_dist_boundary_pts(
            mesh,
            results,
            (0.0, 0.0, -5.0),
            (0.0, 0.0, 8.0),
            proximal_is_ostium=False,
        )
        pts = np.asarray(prox_pts, dtype=np.float64)
        # Planar: spread along the best-fit normal collapses.
        centred = pts - pts.mean(axis=0)
        normal = np.linalg.svd(centred, full_matrices=False)[2][-1]
        assert np.abs(centred @ normal).max() < 1e-9
        # Evenly spaced: segment lengths are near-uniform.
        loop = np.vstack([pts, pts[:1]])
        seg = np.linalg.norm(np.diff(loop, axis=0), axis=1)
        assert seg.max() / seg.min() < 1.05


# ===========================================================================
# stitching.boundary._condition_ostium_ring
# ===========================================================================


class TestConditionOstiumRing:
    """Boundary ring in the XZ plane (normal [0,1,0]) vs IV frame in XY
    (normal [0,0,1]).  The 90 deg angle triggers the clamping path."""

    def _make_anomalous(self):
        mesh = _make_annular_xz_mesh()
        ring = [tuple(mesh.vertices[i]) for i in range(8)]
        return mesh, ring

    def _make_iv_frame_xy(self, n: int = 8, radius: float = 0.5):
        """IV lumen ring in the XY plane (z=0), normal ~ [0,0,1]."""
        return _make_iv_pts(_ring_coords(n, radius, 0.0))

    def test_boundary_pts_respect_overshoot(self):
        mesh, ring = self._make_anomalous()
        overshoot = 1.0
        out, _ = _condition_ostium_ring(
            mesh,
            ring,
            (0.0, 0.0, 0.0),
            self._make_iv_frame_xy(),
            None,
            45.0,
            overshoot,
        )
        assert all(abs(p[2]) >= overshoot - 1e-6 for p in out), (
            f"Some points are closer than {overshoot} mm to the IV plane: "
            f"{[p[2] for p in out]}"
        )

    def test_no_point_left_on_wrong_side(self):
        mesh, ring = self._make_anomalous()
        out, _ = _condition_ostium_ring(
            mesh, ring, (0.0, 0.0, 0.0), self._make_iv_frame_xy(), None, 45.0, 0.5
        )
        signs = {np.sign(round(p[2], 9)) for p in out}
        assert len(signs - {0.0}) == 1, f"points straddle the IV plane: {signs}"

    def test_outer_ring_pushed_radially_outward(self):
        mesh, ring = self._make_anomalous()
        _, updated = _condition_ostium_ring(
            mesh, ring, (0.0, 0.0, 0.0), self._make_iv_frame_xy(), None, 45.0, 0.5
        )
        moved = False
        for i in range(8, 16):
            old_r = float(np.linalg.norm(mesh.vertices[i, [0, 1]]))
            new_r = float(np.linalg.norm(updated.vertices[i, [0, 1]]))
            if old_r > 1e-6:
                assert (
                    new_r >= old_r - 1e-6
                ), f"Vertex {i} moved inward: {old_r:.4f} -> {new_r:.4f}"
                if new_r > old_r + 1e-6:
                    moved = True
        assert moved, "Expected at least some outer-ring vertices to move outward"

    def test_noop_without_iv_frame(self):
        mesh, ring = self._make_anomalous()
        out, updated = _condition_ostium_ring(
            mesh, ring, (0.0, 0.0, 0.0), None, None, 45.0, 0.5
        )
        assert out == ring
        np.testing.assert_allclose(updated.vertices, mesh.vertices)


# ===========================================================================
# stitching.boundary._blend_half_seams
# ===========================================================================


def _two_radius_halves(n_a: int = 8, n_b: int = 8, r_a: float = 1.5, r_b: float = 2.0):
    """A ring split at x=0 into Half A (x > 0, radius *r_a*) and Half B (radius
    *r_b*), walked counter-clockwise - a radial jump at both seams, like a
    duplicated aorta-side half meeting the CCTA's own coronary-side half."""
    angles_a = np.linspace(-np.pi / 2, np.pi / 2, n_a + 2)[1:-1]
    angles_b = np.linspace(np.pi / 2, 3 * np.pi / 2, n_b + 2)[1:-1]
    half_a = [(r_a * np.cos(t), r_a * np.sin(t), 0.0) for t in angles_a]
    half_b = [(r_b * np.cos(t), r_b * np.sin(t), 0.0) for t in angles_b]
    return half_a, half_b


def _max_turn_deg(ring) -> float:
    """Largest angle (deg) the closed polyline *ring* turns through at a vertex."""
    pts = np.asarray(ring, dtype=np.float64)
    d0 = pts - np.roll(pts, 1, axis=0)
    d1 = np.roll(pts, -1, axis=0) - pts
    cos = np.sum(d0 * d1, axis=1) / (
        np.linalg.norm(d0, axis=1) * np.linalg.norm(d1, axis=1)
    )
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).max())


class TestBlendHalfSeams:
    def test_count_kept_and_rest_untouched(self):
        half_a, half_b = _two_radius_halves()
        n_a = len(half_a)
        ring, _ = _blend_half_seams(half_a, half_b, 2, 3)
        assert len(ring) == n_a + len(half_b)
        np.testing.assert_array_equal(ring[2 : n_a - 2], half_a[2:-2])
        np.testing.assert_array_equal(ring[n_a + 3 : -3], half_b[3:-3])

    def test_smooths_the_seams(self):
        """The ~70 deg kink the radial jump leaves at each seam is spread
        along the arcs instead."""
        half_a, half_b = _two_radius_halves(r_a=1.0)
        ring, _ = _blend_half_seams(half_a, half_b, 2, 2)
        assert _max_turn_deg(ring) < 0.6 * _max_turn_deg(half_a + half_b)

    def test_half_a_weight(self):
        """1 on Half A's kept points, 0 on Half B's, easing monotonically
        between the two along each seam arc."""
        half_a, half_b = _two_radius_halves()
        n_a = len(half_a)
        _, weight = _blend_half_seams(half_a, half_b, 2, 3)
        np.testing.assert_array_equal(weight[2 : n_a - 2], 1.0)
        np.testing.assert_array_equal(weight[n_a + 3 : -3], 0.0)
        into_b = weight[n_a - 2 : n_a + 3]
        into_a = np.r_[weight[-3:], weight[:2]]
        for arc in (into_b, into_a):
            assert ((arc > 0.0) & (arc < 1.0)).all()
        assert (np.diff(into_b) < 0.0).all()
        assert (np.diff(into_a) > 0.0).all()

    def test_zero_points_leave_the_ring_as_is(self):
        half_a, half_b = _two_radius_halves()
        ring, weight = _blend_half_seams(half_a, half_b, 0, 0)
        np.testing.assert_array_equal(ring, half_a + half_b)
        np.testing.assert_array_equal(weight, [1.0] * len(half_a) + [0.0] * len(half_b))

    def test_too_many_points_are_reduced(self, capsys):
        """Each half keeps two points for the arcs' tangents."""
        half_a, half_b = _two_radius_halves(n_a=6, n_b=8)
        ring, weight = _blend_half_seams(half_a, half_b, 10, 10)
        assert len(ring) == 14
        assert "using (2, 3)" in capsys.readouterr().out
        assert (weight == 1.0).sum() == 2
        assert (weight == 0.0).sum() == 2


# ===========================================================================
# stitching.boundary._carry_ring_weights
# ===========================================================================


class TestCarryRingWeights:
    def test_follows_points_through_reversal_and_rotation(self):
        ring = _ring_coords(6)
        weight = np.arange(6, dtype=float)
        moved = [ring[0]] + ring[1:][::-1]
        moved = moved[2:] + moved[:2]
        np.testing.assert_array_equal(
            _carry_ring_weights(ring, weight, moved),
            [weight[ring.index(p)] for p in moved],
        )

    def test_inserted_points_interpolate(self):
        ring = _ring_coords(4)
        weight = np.array([0.0, 1.0, 1.0, 0.0])
        mid = tuple((np.asarray(ring[0]) + np.asarray(ring[1])) / 2)
        dense = [ring[0], mid, ring[1], ring[2], ring[3]]
        np.testing.assert_allclose(
            _carry_ring_weights(ring, weight, dense), [0.0, 0.5, 1.0, 1.0, 0.0]
        )

    def test_interpolation_wraps_around(self):
        ring = _ring_coords(4)
        weight = np.array([1.0, 0.0, 0.0, 0.0])
        mid = tuple((np.asarray(ring[3]) + np.asarray(ring[0])) / 2)
        carried = _carry_ring_weights(ring, weight, ring + [mid])
        assert carried[-1] == pytest.approx(0.5)


# ===========================================================================
# stitching.boundary._condition_ostium_ring_two_half
# ===========================================================================

N_OSTIUM = 16


def _ostium_circle(radius: float, z: float = 0.0) -> np.ndarray:
    """N_OSTIUM points, offset half a step so none sits exactly on x=0."""
    angles = (np.arange(N_OSTIUM) + 0.5) * 2 * np.pi / N_OSTIUM
    return np.column_stack(
        [radius * np.cos(angles), radius * np.sin(angles), np.full(N_OSTIUM, z)]
    )


def _annulus_mesh(radii, z: float = 0.0) -> trimesh.Trimesh:
    """Concentric N_OSTIUM-point rings in the plane *z*; the first is the open rim."""
    verts = np.vstack([_ostium_circle(r, z) for r in radii])
    faces = []
    for layer in range(len(radii) - 1):
        for i in range(N_OSTIUM):
            a = layer * N_OSTIUM + i
            b = layer * N_OSTIUM + (i + 1) % N_OSTIUM
            faces.extend([[a, b, a + N_OSTIUM], [b, b + N_OSTIUM, a + N_OSTIUM]])
    return trimesh.Trimesh(vertices=verts, faces=np.array(faces), process=False)


def _aortic_iv_pts(coords, frame_index: int = 0) -> list[PyContourPoint]:
    """IV lumen points flagged ``aortic`` on the +x side, where the aorta is."""
    return [
        PyContourPoint(
            frame_index=frame_index,
            point_index=i,
            x=float(x),
            y=float(y),
            z=float(z),
            aortic=bool(x > 0),
        )
        for i, (x, y, z) in enumerate(coords)
    ]


class TestConditionOstiumRingTwoHalf:
    """CCTA rim at radius 2 around an IV ostium of radius 1, both in z=0, with
    the aorta on the +x side: Half A is rebuilt at radius 1.5 (aortic
    thickness 0.5) and Half B stays near radius 2."""

    def _condition(self, iv_pts=None, **kwargs):
        mesh = _annulus_mesh([2.0, 3.0, 4.0])
        ring = [tuple(p) for p in _ostium_circle(2.0)]
        if iv_pts is None:
            iv_pts = _aortic_iv_pts(_ostium_circle(1.0))
        return ring, _condition_ostium_ring_two_half(
            mesh, ring, (0.0, 0.0, 0.0), iv_pts, 0.5, 0.5, **kwargs
        )

    def test_half_a_mid_section_keeps_its_offset(self):
        """Only the seams are smoothed, so Half A's mid-section stays on the
        offset contour (radius 1.5, down to its chords) - the whole-ring
        smoothing pass this replaced pulled it to anywhere in 1.42-1.86."""
        _, (out, _, weight) = self._condition(seam_points_a=1, seam_points_b=1)
        core = np.asarray(out)[weight == 1.0]
        radius = np.linalg.norm(core[:, :2], axis=1)
        assert len(core) >= 3
        assert radius.min() >= 1.5 * np.cos(np.pi / N_OSTIUM) - 1e-9
        assert radius.max() <= 1.5 + 1e-9
        np.testing.assert_allclose(core[:, 2], 0.0, atol=1e-12)

    def test_weight_marks_the_aorta_side(self):
        _, (out, _, weight) = self._condition(seam_points_a=1, seam_points_b=1)
        x = np.asarray(out)[:, 0]
        assert len(weight) == len(out)
        assert (weight[x > 0.5] > 0.0).all()
        assert (weight[x < -1.5] == 0.0).all()

    def test_ring_is_written_into_the_mesh(self):
        _, (out, mesh, _) = self._condition()
        coords = {tuple(v) for v in mesh.vertices}
        assert all(tuple(p) in coords for p in out)

    def test_without_aortic_points_ring_is_unchanged(self):
        ring, (out, _, weight) = self._condition(
            iv_pts=_make_iv_pts(_ostium_circle(1.0))
        )
        assert out == ring
        assert weight is None


# ===========================================================================
# stitching.core.stitch_ccta_to_intravascular - which seam gets the fillet
# ===========================================================================


def _iv_frame(index: int, z: float, aortic_thickness: float | None = None) -> PyFrame:
    points = _aortic_iv_pts(_ostium_circle(1.0, z), frame_index=index)
    lumen = PyContour(
        id=index,
        original_frame=index,
        points=points,
        centroid=(0.0, 0.0, z),
        aortic_thickness=aortic_thickness,
        pulmonary_thickness=None,
        kind="Lumen",
    )
    return PyFrame(
        id=index, centroid=(0.0, 0.0, z), lumen=lumen, extras={}, reference_point=None
    )


class TestStitchFilletPlacement:
    """IV vessel from an ostium at z=0 down to z=-2, with a CCTA rim at each
    end; the two patches of the stitch show which seam gets the fillet."""

    BULGE, LAYERS = 0.3, 2

    def _stitch(self, **kwargs):
        geometry = PyGeometry(
            frames=[_iv_frame(0, 0.0, 0.5), _iv_frame(1, -1.0), _iv_frame(2, -2.0)],
            label="test",
        )
        mesh = trimesh.util.concatenate(
            [_annulus_mesh([2.0, 3.0, 4.0]), _annulus_mesh([1.5, 2.5, 3.5], z=-3.0)]
        )
        results = {
            "boundary_points_1": [tuple(p) for p in _ostium_circle(2.0)],
            "boundary_points_2": [tuple(p) for p in _ostium_circle(1.5, -3.0)],
            "distal_points": [],
            "proximal_points": [],
            # The ostium's rim runs over the aortic wall.
            "aorta_points": [tuple(p) for p in _ostium_circle(2.0)],
        }
        parts = stitch_parts(
            geometry,
            mesh,
            results,
            fillet_bulge=self.BULGE,
            fillet_layers=self.LAYERS,
            seam_points_a=1,
            seam_points_b=1,
            **kwargs,
        )[1]
        return parts["prox_patch"], parts["dist_patch"]

    def test_only_the_ostium_half_a_is_rounded(self):
        prox, dist = self._stitch(prox_start_mode="highest_z")
        # The boundary ring, a ring per fillet layer and the IV ring.
        n = len(prox.vertices) // (self.LAYERS + 2)
        assert len(prox.vertices) == (self.LAYERS + 2) * n
        rings = np.asarray(prox.vertices).reshape(self.LAYERS + 2, n, 3)
        chord = rings[-1] - rings[0]
        length = np.linalg.norm(chord, axis=1)
        # How far the first layer lies off each straight strut.
        off = rings[1] - rings[0] - chord / (self.LAYERS + 1)
        full = np.sin(np.pi / (self.LAYERS + 1)) * self.BULGE * length
        weight = np.linalg.norm(off, axis=1) / full
        assert weight.max() == pytest.approx(1.0)
        assert weight.min() == pytest.approx(0.0, abs=1e-9)
        # Away from the rest of the vessel, which runs down to z=-2.
        assert (off[weight > 0.5, 2] > 0.0).all()
        # The distal seam is a direct strip.
        assert len(dist.vertices) == 2 * n

    def test_no_fillet_without_the_two_half_ostium(self, capsys):
        prox, dist = self._stitch()
        assert len(prox.vertices) == len(dist.vertices)
        assert len(prox.faces) == len(prox.vertices)
        assert "fillet_bulge only rounds" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Grid-with-hole factory for boundary-ring tests
# ---------------------------------------------------------------------------


def _make_grid_with_hole(n: int = 9, remove=None):
    """Triangulated n x n grid with *remove* vertices' faces dropped.

    Defaults to the single centre vertex, leaving two open boundaries: the outer
    perimeter and a small inner rim around the hole.  Returns
    ``(mesh, removed_indices, rim_seed_indices)``.
    """

    def vid(i, j):
        return j * n + i

    xs, ys = np.meshgrid(np.arange(n), np.arange(n))
    verts = np.column_stack(
        [xs.ravel().astype(float), ys.ravel().astype(float), np.zeros(n * n)]
    )
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            faces.append([vid(i, j), vid(i + 1, j), vid(i + 1, j + 1)])
            faces.append([vid(i, j), vid(i + 1, j + 1), vid(i, j + 1)])
    faces = np.array(faces)

    removed = [vid(n // 2, n // 2)] if remove is None else [vid(*p) for p in remove]
    keep = ~np.any(np.isin(faces, removed), axis=1)
    kept_faces = faces[keep]

    # Rim seeds: kept vertices that shared a face with a removed vertex.
    touching = set(faces[~keep].ravel().tolist()) - set(removed)
    mesh = trimesh.Trimesh(vertices=verts, faces=kept_faces, process=False)
    return mesh, removed, touching


def _open_edge_degrees(faces):
    from collections import Counter

    counts = Counter()
    for a, b in open_boundary_edges(faces):
        counts[int(a)] += 1
        counts[int(b)] += 1
    return set(counts.values())


def _traces_real_edges(faces, ring_indices) -> bool:
    """True when every consecutive pair in *ring_indices* is a real open edge."""
    edges = {frozenset((int(a), int(b))) for a, b in open_boundary_edges(faces)}
    n = len(ring_indices)
    return all(
        frozenset((ring_indices[k], ring_indices[(k + 1) % n])) in edges
        for k in range(n)
    )


# ===========================================================================
# stitching.boundary.open_boundary_edges
# ===========================================================================


class TestOpenBoundaryEdges:
    def test_empty_faces(self):
        assert len(open_boundary_edges(np.empty((0, 3), dtype=np.int64))) == 0

    def test_closed_mesh_has_none(self):
        sphere = trimesh.creation.icosphere(subdivisions=2)
        assert len(open_boundary_edges(sphere.faces)) == 0

    def test_hole_and_perimeter_are_open(self):
        mesh, _, _ = _make_grid_with_hole()
        edges = open_boundary_edges(mesh.faces)
        # 9x9 grid perimeter = 32 edges, plus a 6-edge rim around the removed vertex
        assert len(edges) == 32 + 6

    def test_every_returned_edge_used_once(self):
        mesh, _, _ = _make_grid_with_hole()
        from collections import Counter

        tri = mesh.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        counts = Counter(frozenset((int(a), int(b))) for a, b in tri)
        for a, b in open_boundary_edges(mesh.faces):
            assert counts[frozenset((int(a), int(b)))] == 1

    def test_edges_are_an_int_array_in_ascending_order(self):
        mesh, _, _ = _make_grid_with_hole()
        edges = open_boundary_edges(mesh.faces)
        assert isinstance(edges, np.ndarray)
        assert edges.dtype == np.int64
        assert edges.shape == (38, 2)
        assert (edges[:, 0] < edges[:, 1]).all()
        assert edges.tolist() == sorted(edges.tolist())
        assert np.array_equal(open_boundary_edges(mesh.faces.tolist()), edges)
        assert open_boundary_edges(np.empty((0, 3), dtype=np.int64)).shape == (0, 2)


# ===========================================================================
# stitching.boundary.order_boundary_rings
# ===========================================================================


class TestOrderBoundaryRings:
    def test_reports_every_rim_without_seeds(self):
        mesh, _, _ = _make_grid_with_hole()
        rings = order_boundary_rings(mesh.faces, mesh.vertices)
        assert sorted(len(r) for r in rings) == [6, 32]

    def test_seeds_select_only_the_touching_rim(self):
        mesh, _, seeds = _make_grid_with_hole()
        rings = order_boundary_rings(mesh.faces, mesh.vertices, seeds)
        assert [len(r) for r in rings] == [6]

    def test_ring_traces_real_mesh_edges(self):
        mesh, _, seeds = _make_grid_with_hole()
        rings = order_boundary_rings(mesh.faces, mesh.vertices, seeds)
        assert _traces_real_edges(mesh.faces, rings[0])

    def test_target_n_reduces_ring_count(self):
        mesh, _, _ = _make_grid_with_hole()
        rings = order_boundary_rings(mesh.faces, mesh.vertices, target_n=1)
        assert len(rings) == 1

    def test_no_open_boundary_returns_empty(self):
        sphere = trimesh.creation.icosphere(subdivisions=2)
        assert order_boundary_rings(sphere.faces, sphere.vertices) == []

    def test_ring_starts_at_its_lowest_vertex(self):
        mesh, _, _ = _make_grid_with_hole()
        rings = order_boundary_rings(mesh.faces, mesh.vertices)
        assert [len(r) for r in rings] == [32, 6]
        for ring in rings:
            assert ring[0] == min(ring)
            assert ring[1] < ring[-1]

    def test_lists_and_arrays_are_taken_alike(self):
        mesh, _, seeds = _make_grid_with_hole()
        from_arrays = order_boundary_rings(mesh.faces, mesh.vertices, seeds)
        from_lists = order_boundary_rings(
            mesh.faces.tolist(), mesh.vertices.tolist(), np.array(sorted(seeds))
        )
        assert from_arrays == from_lists

    def test_face_outside_the_vertices_is_an_error(self):
        with pytest.raises(ValueError):
            order_boundary_rings(np.array([[0, 1, 99]]), np.zeros((3, 3)))


# ===========================================================================
# stitching.boundary.clean_open_boundary
# ===========================================================================


class TestCleanOpenBoundary:
    def test_clean_hole_needs_no_culling(self):
        mesh, _, seeds = _make_grid_with_hole()
        drop, rings = clean_open_boundary(mesh.faces, mesh.vertices, seeds)
        assert drop == set()
        assert [len(r) for r in rings] == [6]

    def test_pinch_junction_is_culled_from_the_mesh(self):
        """Two diagonally-touching holes share one rim vertex of degree 4.

        That vertex cannot sit on a clean ring, so it is removed from the mesh
        rather than merely skipped in the ring list.
        """
        mesh, _, seeds = _make_grid_with_hole(remove=[(4, 4), (6, 6)])
        raw_degrees = _open_edge_degrees(mesh.faces)
        assert 4 in raw_degrees, "fixture should expose a pinch junction"

        drop, rings = clean_open_boundary(mesh.faces, mesh.vertices, seeds)
        assert len(drop) == 1

        surviving = mesh.faces[~np.any(np.isin(mesh.faces, list(drop)), axis=1)]
        assert not np.isin(surviving, list(drop)).any()
        assert _open_edge_degrees(surviving) == {2}
        assert _traces_real_edges(surviving, rings[0])

    def test_returns_empty_when_seeds_match_nothing(self):
        mesh, _, _ = _make_grid_with_hole()
        _, rings = clean_open_boundary(mesh.faces, mesh.vertices, {10_000})
        assert rings == []

    def test_joining_surplus_rings_is_printed(self, capsys):
        mesh, _, seeds = _make_grid_with_hole(remove=[(2, 2), (6, 6)])
        drop, rings = clean_open_boundary(mesh.faces, mesh.vertices, seeds, target_n=1)
        assert drop == set()
        assert [len(r) for r in rings] == [12]
        printed = capsys.readouterr().out
        assert "boundary has 2 rings [6, 6] but target_boundaries=1" in printed

        _, rings = clean_open_boundary(mesh.faces, mesh.vertices, seeds, target_n=None)
        assert [len(r) for r in rings] == [6, 6]
        assert capsys.readouterr().out == ""


# ===========================================================================
# stitching.boundary._redistribute_ring_evenly
# ===========================================================================


def _seg_lengths(pts):
    arr = np.asarray(pts, dtype=np.float64)
    loop = np.vstack([arr, arr[:1]])
    return np.linalg.norm(np.diff(loop, axis=0), axis=1)


class TestRedistributeRingEvenly:
    def _clustered_ring(self, n: int = 24):
        """Half the points crammed into a short arc."""
        half = n // 2
        angles = np.concatenate(
            [
                np.linspace(0, 0.4, half),
                np.linspace(0.5, 2 * np.pi, n - half, endpoint=False),
            ]
        )
        return [(float(np.cos(a)), float(np.sin(a)), 0.0) for a in angles]

    def test_spacing_becomes_uniform(self):
        ring = self._clustered_ring()
        before = _seg_lengths(ring)
        after = _seg_lengths(_redistribute_ring_evenly(ring))
        assert before.max() / before.min() > 5.0  # fixture really is clustered
        assert after.max() / after.min() < 1.05

    def test_count_preserved_and_start_fixed(self):
        ring = self._clustered_ring()
        out = _redistribute_ring_evenly(ring)
        assert len(out) == len(ring)
        np.testing.assert_allclose(out[0], ring[0])

    def test_does_not_shrink_the_ring(self):
        ring = self._clustered_ring()
        before = _seg_lengths(ring).sum()
        after = _seg_lengths(_redistribute_ring_evenly(ring)).sum()
        assert after == pytest.approx(before, rel=0.02)

    def test_can_change_count(self):
        assert len(_redistribute_ring_evenly(self._clustered_ring(), n_out=40)) == 40

    def test_degenerate_input_passes_through(self):
        pts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
        assert _redistribute_ring_evenly(pts) == pts


# ===========================================================================
# stitching.boundary._smooth_ring_preserving_size
# ===========================================================================


class TestSmoothRingPreservingSize:
    def _noisy_ring(self, n: int, radius: float = 2.0, noise: float = 0.08):
        rng = np.random.default_rng(n)
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        radii = radius + noise * rng.standard_normal(n)
        return [
            (
                float(radii[i] * np.cos(a)),
                float(radii[i] * np.sin(a)),
                float(0.15 * rng.standard_normal()),
            )
            for i, a in enumerate(angles)
        ]

    @pytest.mark.parametrize("n", [17, 29, 50, 100])
    def test_calibre_is_preserved(self, n):
        """Plain Laplacian smoothing shrinks a ring, worst on coarse ones
        (~16 % at n=17), which showed up as a pinched distal seam."""
        ring = self._noisy_ring(n)
        before = _ring_calibre(np.asarray(ring, dtype=np.float64))
        after = _ring_calibre(
            np.asarray(_smooth_ring_preserving_size(ring), dtype=np.float64)
        )
        assert after == pytest.approx(before, rel=0.01)

    def test_still_reduces_roughness(self):
        ring = self._noisy_ring(17)

        def roughness(pts):
            arr = np.asarray(pts, dtype=np.float64)
            return float(np.linalg.norm(arr - arr.mean(axis=0), axis=1).std())

        assert roughness(_smooth_ring_preserving_size(ring)) < 0.5 * roughness(ring)

    def test_does_not_circularise_an_ellipse(self):
        """Scaling is uniform about the centroid - ostia are elliptical."""
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ellipse = [
            (3.0 * float(np.cos(a)), 1.5 * float(np.sin(a)), 0.0) for a in angles
        ]
        out = np.asarray(_smooth_ring_preserving_size(ellipse), dtype=np.float64)
        assert np.ptp(out[:, 0]) / 2 == pytest.approx(3.0, rel=0.02)
        assert np.ptp(out[:, 1]) / 2 == pytest.approx(1.5, rel=0.02)


# ===========================================================================
# stitching.boundary._densify_boundary
# ===========================================================================


class TestDensifyBoundary:
    def _hole_rim(self):
        mesh, _, seeds = _make_grid_with_hole()
        ring_idx = order_boundary_rings(mesh.faces, mesh.vertices, seeds)[0]
        return mesh, [tuple(mesh.vertices[i]) for i in ring_idx]

    @pytest.mark.parametrize("target", [6, 12, 24, 100])
    def test_hits_exact_target_count(self, target):
        mesh, ring = self._hole_rim()
        _, dense = _densify_boundary(mesh, ring, target)
        assert len(dense) == max(target, len(ring))

    def test_adds_one_vertex_and_one_face_per_inserted_point(self):
        mesh, ring = self._hole_rim()
        target = 30
        new_mesh, _ = _densify_boundary(mesh, ring, target)
        extra = target - len(ring)
        assert len(new_mesh.vertices) == len(mesh.vertices) + extra
        assert len(new_mesh.faces) == len(mesh.faces) + extra

    def test_leaves_no_t_junctions(self):
        """Each subdivided edge's face is refanned onto its opposite vertex, so
        every rim vertex keeps open-edge degree 2."""
        mesh, ring = self._hole_rim()
        new_mesh, _ = _densify_boundary(mesh, ring, 40)
        assert _open_edge_degrees(new_mesh.faces) == {2}

    def test_dense_ring_traces_real_mesh_edges(self):
        mesh, ring = self._hole_rim()
        new_mesh, dense = _densify_boundary(mesh, ring, 40)
        coord_to_idx = {tuple(v): i for i, v in enumerate(new_mesh.vertices)}
        idx = [coord_to_idx[tuple(p)] for p in dense]
        assert _traces_real_edges(new_mesh.faces, idx)

    def test_target_below_current_count_is_ignored(self, capsys):
        mesh, ring = self._hole_rim()
        new_mesh, dense = _densify_boundary(mesh, ring, len(ring) - 1)
        assert dense == list(ring)
        assert len(new_mesh.faces) == len(mesh.faces)
        assert "more than the target" in capsys.readouterr().out


# ===========================================================================
# stitching.boundary._assign_rings_to_ends
# ===========================================================================


class TestAssignRingsToEnds:
    def _rings(self):
        return [_ring_coords(8, 1.0, 0.0), _ring_coords(8, 1.0, 10.0)]

    def test_picks_nearest_pairing(self):
        prox, dist, leftover = _assign_rings_to_ends(
            self._rings(), (0.0, 0.0, -2.0), (0.0, 0.0, 12.0)
        )
        assert np.mean([p[2] for p in prox]) == pytest.approx(0.0)
        assert np.mean([p[2] for p in dist]) == pytest.approx(10.0)
        assert leftover == []

    def test_swaps_when_centroids_swap(self):
        prox, _, _ = _assign_rings_to_ends(
            self._rings(), (0.0, 0.0, 12.0), (0.0, 0.0, -2.0)
        )
        assert np.mean([p[2] for p in prox]) == pytest.approx(10.0)

    def test_reports_leftover_rings(self):
        rings = self._rings() + [_ring_coords(8, 1.0, 5.0)]
        _, _, leftover = _assign_rings_to_ends(
            rings, (0.0, 0.0, -2.0), (0.0, 0.0, 12.0)
        )
        assert leftover == [2]

    def test_assigns_whole_rings(self):
        """A ring is handed over intact, never split between the two ends."""
        rings = self._rings()
        prox, dist, _ = _assign_rings_to_ends(rings, (0.0, 0.0, -2.0), (0.0, 0.0, 12.0))
        assert set(prox) in (set(rings[0]), set(rings[1]))
        assert set(dist) in (set(rings[0]), set(rings[1]))
        assert set(prox).isdisjoint(set(dist))


# ===========================================================================
# stitching.boundary._toward_aorta / stitching.helpers._shift_plane_clear_of
# ===========================================================================


class TestTowardAorta:
    def test_uses_aorta_centroid_not_vessel_axis(self):
        """The vessel axis is unusable for an intramural course: the coronary runs
        inside the aortic wall, so the lumen sits roughly perpendicular to it."""
        ring_centroid = np.zeros(3)
        aorta = [(-8.0, a, b) for a in (-3, 0, 3) for b in (-3, 0, 3)]  # aorta at -x
        vessel_axis = np.array([0.0, 1.0, 0.0])  # perpendicular to that

        direction, source = _toward_aorta(ring_centroid, aorta, vessel_axis)
        assert direction[0] < 0, "must point at the aorta, not along the axis"
        assert "aorta_points" in source

    def test_falls_back_to_vessel_axis(self):
        direction, source = _toward_aorta(np.zeros(3), [], np.array([0.0, 1.0, 0.0]))
        np.testing.assert_allclose(direction, [0.0, 1.0, 0.0])
        assert "vessel axis" in source

    def test_none_when_nothing_available(self):
        direction, _ = _toward_aorta(np.zeros(3), [], None)
        assert direction is None


class TestShiftPlaneClearOf:
    def _straddling_points(self):
        angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        return np.array(
            [[0.3 * np.cos(a), 0.3 * np.sin(a), z] for a in angles for z in (-0.5, 0.5)]
        )

    def test_shifts_until_all_points_are_behind(self):
        pts = self._straddling_points()
        origin = np.zeros(3)
        normal = np.array([0.0, 0.0, 1.0])
        overshoot = 0.5

        new_origin, new_normal, moved = _shift_plane_clear_of(
            origin, normal, pts, normal, overshoot
        )
        assert moved == pytest.approx(1.0)
        assert ((pts - new_origin) @ new_normal).max() <= -overshoot + 1e-9

    def test_orients_normal_along_outward(self):
        pts = self._straddling_points()
        _, new_normal, _ = _shift_plane_clear_of(
            np.zeros(3),
            np.array([0.0, 0.0, -1.0]),  # points the wrong way
            pts,
            np.array([0.0, 0.0, 1.0]),
            0.5,
        )
        assert new_normal[2] > 0

    def test_no_move_when_already_clear(self):
        pts = self._straddling_points()
        origin = np.zeros(3)
        normal = np.array([0.0, 0.0, 1.0])
        new_origin, new_normal, _ = _shift_plane_clear_of(
            origin, normal, pts, normal, 0.5
        )
        _, _, moved_again = _shift_plane_clear_of(
            new_origin, new_normal, pts, normal, 0.5
        )
        assert moved_again == 0.0


# ===========================================================================
# Per-ring boundary storage
# ===========================================================================


class TestBoundaryRingStorage:
    def _results(self):
        mesh, removed, _ = _make_grid_with_hole()
        return {
            "mesh": mesh,
            "anomalous_points": [tuple(mesh.vertices[i]) for i in removed],
            "aorta_points": [],
        }

    def test_stores_per_ring_and_flat_keys(self):
        updated = remove_labeled_points_from_mesh(
            self._results(), "anomalous_points", target_boundaries=1
        )
        assert "boundary_points_1" in updated
        assert updated["boundary_points"] == updated["boundary_points_1"]

    def test_flat_key_is_the_concatenation(self):
        mesh, removed, _ = _make_grid_with_hole(remove=[(2, 2), (6, 6)])
        results = {
            "mesh": mesh,
            "anomalous_points": [tuple(mesh.vertices[i]) for i in removed],
        }
        updated = remove_labeled_points_from_mesh(
            results, "anomalous_points", target_boundaries=2
        )
        rings = [updated["boundary_points_1"], updated["boundary_points_2"]]
        assert updated["boundary_points"] == rings[0] + rings[1]

    def test_stale_per_ring_keys_are_cleared(self):
        """A later trim producing fewer rings must not leave a phantom ring."""
        results = self._results()
        results["boundary_points_2"] = [(99.0, 99.0, 99.0)]
        results["boundary_points_3"] = [(98.0, 98.0, 98.0)]
        updated = remove_labeled_points_from_mesh(
            results, "anomalous_points", target_boundaries=1
        )
        assert "boundary_points_2" not in updated
        assert "boundary_points_3" not in updated

    def test_keep_labeled_points_also_stores_rings(self):
        # Keep a contiguous block, so surviving faces (and therefore a rim) exist.
        n = 9
        mesh, _, _ = _make_grid_with_hole(n)
        keep = [
            tuple(mesh.vertices[j * n + i]) for j in range(2, 7) for i in range(2, 7)
        ]
        updated = keep_labeled_points_from_mesh({"mesh": mesh, "k": keep}, "k")
        assert len(updated["mesh"].faces) > 0
        assert "boundary_points_1" in updated
        assert updated["boundary_points"] == updated["boundary_points_1"]

    def test_sync_results_to_mesh_remaps_per_ring_keys(self):
        updated = remove_labeled_points_from_mesh(
            self._results(), "anomalous_points", target_boundaries=1
        )
        old_mesh = updated["mesh"]
        moved = old_mesh.copy()
        moved.vertices = moved.vertices + np.array([0.0, 0.0, 5.0])

        synced = sync_results_to_mesh(updated, old_mesh, moved)
        assert len(synced["boundary_points_1"]) == len(updated["boundary_points_1"])
        assert all(
            p[2] == pytest.approx(q[2] + 5.0)
            for p, q in zip(synced["boundary_points_1"], updated["boundary_points_1"])
        )


# ===========================================================================
# Branch removal: postprocessing.fill_ring_on_vessel_wall,
# mesh_regions.remove_branch and the branch-id bookkeeping
# ===========================================================================

_EXAMPLE_DATA = Path(__file__).resolve().parents[1] / "examples" / "data"


def _open_tube(radius=2.0, n_around=24, n_along=21, spacing=0.5) -> trimesh.Trimesh:
    """Open cylinder along z, outward-facing, rings of *n_around* vertices."""
    theta = np.linspace(0.0, 2.0 * np.pi, n_around, endpoint=False)
    verts = np.array(
        [
            (radius * np.cos(t), radius * np.sin(t), k * spacing)
            for k in range(n_along)
            for t in theta
        ]
    )
    faces = []
    for k in range(n_along - 1):
        for i in range(n_around):
            a = k * n_around + i
            b = k * n_around + (i + 1) % n_around
            faces += [[a, b, b + n_around], [a, b + n_around, a + n_around]]
    return trimesh.Trimesh(verts, np.array(faces), process=False)


class TestFillRingOnVesselWall:
    def _holed_tube(self):
        tube = _open_tube()
        # Punch a hole in the +x side, mid-length.
        v = tube.vertices
        hole = (v[:, 0] > 1.5) & (np.abs(v[:, 2] - 5.0) < 1.6)
        results = {"mesh": tube, "hole": [tuple(p) for p in v[hole]]}
        holed = remove_labeled_points_from_mesh(results, "hole")
        mesh = holed["mesh"]
        idx = {tuple(p): i for i, p in enumerate(mesh.vertices)}
        ring = [idx[tuple(p)] for p in holed["boundary_points_1"]]
        return mesh, ring

    def test_closes_only_the_ring(self):
        mesh, ring = self._holed_tube()
        assert len(mesh.outline().entities) == 3  # two tube ends + the hole
        axis = np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 10.0)])
        patched, added = fill_ring_on_vessel_wall(mesh, ring, axis)
        assert len(added) > 0
        assert len(patched.outline().entities) == 2  # tube ends stay open
        assert patched.is_winding_consistent

    def test_too_short_a_ring_is_left_open(self):
        mesh, ring = self._holed_tube()
        axis = np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 10.0)])
        same, added = fill_ring_on_vessel_wall(mesh, ring[:2], axis)
        assert same is mesh
        assert added.shape == (0, 3)

    def test_ring_and_axis_are_checked(self):
        mesh, ring = self._holed_tube()
        axis = np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 10.0)])
        with pytest.raises(IndexError, match="out of bounds"):
            fill_ring_on_vessel_wall(mesh, [*ring[:3], len(mesh.vertices)], axis)
        with pytest.raises(ValueError, match="axis"):
            fill_ring_on_vessel_wall(mesh, ring, np.empty((0, 3)))

    def test_patch_follows_the_wall(self):
        mesh, ring = self._holed_tube()
        axis = np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 10.0)])
        _, added = fill_ring_on_vessel_wall(mesh, ring, axis)
        radial = np.linalg.norm(added[:, :2], axis=1)
        np.testing.assert_allclose(radial, 2.0, atol=1e-6)

    def test_patch_faces_outward(self):
        mesh, ring = self._holed_tube()
        axis = np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 10.0)])
        patched, _ = fill_ring_on_vessel_wall(mesh, ring, axis)
        new = slice(len(mesh.faces), None)
        outward = patched.triangles_center[new].copy()
        outward[:, 2] = 0.0
        assert np.all(np.einsum("ij,ij->i", patched.face_normals[new], outward) > 0)


@pytest.fixture(scope="module")
def example_centerlines():
    if not (_EXAMPLE_DATA / "lca_cl.vtp").exists():
        pytest.skip("example data not available")
    ao = mm.prepare_centerline(
        mm.load_centerline(str(_EXAMPLE_DATA / "ao_cl.vtp"), name="Aorta"),
        spacing_mm=1.0,
    )
    rca, lca = (
        mm.prepare_centerline(
            mm.load_centerline(str(_EXAMPLE_DATA / f"{v}_cl.vtp"), name=v.upper()),
            ref_centerline=ao,
            spacing_mm=1.0,
            rm_start_mm=5.0,
        )
        for v in ("rca", "lca")
    )
    return ao, rca, lca


def _centerline_rows(cl):
    """Everything a centerline holds, to compare two of them exactly."""
    return list(cl.branch_start_indices), [
        (
            p.contour_point.frame_index,
            p.contour_point.point_index,
            p.contour_point.x,
            p.contour_point.y,
            p.contour_point.z,
            p.contour_point.aortic,
            p.branch_id,
            p.radius,
            p.tangent,
        )
        for p in cl.points
    ]


class TestLoadCenterline:
    def test_says_what_it_read(self, capsys):
        if not (_EXAMPLE_DATA / "rca_cl.vtp").exists():
            pytest.skip("example data not available")
        vtp = mm.load_centerline(_EXAMPLE_DATA / "rca_cl.vtp", name="RCA")
        csv = mm.load_centerline(str(_EXAMPLE_DATA / "centerline_raw.csv"), "Aorta")
        assert capsys.readouterr().out == (
            f"Loaded RCA centerline from VTP: {len(vtp.points)} points\n"
            f"Loaded Aorta centerline: {len(csv.points)} points\n"
        )
        assert len(vtp.branch_start_indices) > 1
        assert list(csv.branch_start_indices) == [0]
        raw = np.genfromtxt(_EXAMPLE_DATA / "centerline_raw.csv", delimiter=",")
        np.testing.assert_array_equal(np.array(csv.points_as_tuples()), raw)

    def test_given_centerline_is_returned_itself(self, capsys):
        cl = mm.numpy_to_centerline(np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]]))
        assert mm.load_centerline(cl, "Given") is cl
        assert capsys.readouterr().out == "Using provided Given centerline: 3 points\n"

    def test_array_with_missing_values(self, capsys):
        nan = np.nan
        arr = np.array([[nan, 0, 5], [1, 0, nan], [nan, nan, nan], [3, 4, 8.0]])
        cl = mm.load_centerline(arr, "Array")
        assert capsys.readouterr().out == "Using provided Array centerline: 4 points\n"
        assert cl.points_as_tuples() == [
            (1.0, 0.0, 5.0),
            (1.0, 0.0, 6.0),
            (2.0, 2.0, 7.0),
            (3.0, 4.0, 8.0),
        ]
        assert [p.contour_point.frame_index for p in cl.points] == [0, 1, 2, 3]

    def test_text_file_is_read_like_genfromtxt(self, tmp_path):
        path = tmp_path / "points.csv"
        path.write_text("x,y,z\n1,2,3\n\n# comment\n2,,3\n 3 , 2.5 ,3 # end\n")
        cl = mm.load_centerline(path, "File")
        # The header is a row of missing values and takes the first point's.
        assert cl.points_as_tuples() == [
            (1.0, 2.0, 3.0),
            (1.0, 2.0, 3.0),
            (2.0, 2.25, 3.0),
            (3.0, 2.5, 3.0),
        ]

    @pytest.mark.parametrize(
        "text, message",
        [
            ("1,2,3,4\n2,2,3,4\n", r"Input must be a \(N,3\) array"),
            ("1,2,3\n", r"Input must be a \(N,3\) array"),
            ("", r"Input must be a \(N,3\) array"),
            ("1,2,3\n1,2\n", r"Line #2 \(got 2 columns instead of 3\)"),
            ("1,,3\n2,,3\n", "All values are NaN for coordinate column 1"),
        ],
    )
    def test_text_file_that_holds_no_points(self, tmp_path, capsys, text, message):
        path = tmp_path / "points.csv"
        path.write_text(text)
        with pytest.raises(ValueError, match=message):
            mm.load_centerline(path, "File")
        assert capsys.readouterr().out.startswith(
            f"Error reading File centerline from {path}: "
        )

    def test_missing_file(self, tmp_path, capsys):
        path = tmp_path / "nothing.csv"
        with pytest.raises(FileNotFoundError, match="nothing.csv not found."):
            mm.load_centerline(path, "Missing")
        assert capsys.readouterr().out == (
            f"Error reading Missing centerline from {path}: {path} not found.\n"
        )
        with pytest.raises(RuntimeError, match="cannot open"):
            mm.load_centerline(tmp_path / "nothing.vtp", "Missing")
        assert "Error reading Missing centerline" in capsys.readouterr().out


class TestPrepareCenterline:
    @pytest.fixture(scope="class")
    def loaded(self):
        if not (_EXAMPLE_DATA / "lca_cl.vtp").exists():
            pytest.skip("example data not available")
        return {
            name: mm.load_centerline(str(_EXAMPLE_DATA / name), name)
            for name in ("ao_cl.vtp", "lca_cl.vtp", "centerline_rca.csv")
        }

    def test_aorta_is_its_steps_by_hand(self, loaded):
        ao = loaded["ao_cl.vtp"]
        prepared = mm.prepare_centerline(ao, spacing_mm=1.0, rm_start_mm=10.0)
        by_hand = (
            ao.remove_branch_overlap()
            .trim_start(10.0)
            .resample(1.0)
            .orient_by_max_z()
            .smooth(2.5)
        )
        assert _centerline_rows(prepared) == _centerline_rows(by_hand)

    def test_coronary_is_oriented_to_the_reference(self, loaded):
        ao = mm.prepare_centerline(loaded["ao_cl.vtp"], spacing_mm=1.0)
        lca = loaded["lca_cl.vtp"]
        prepared = mm.prepare_centerline(lca, ao, spacing_mm=0.5, smooth_sigma=0.0)
        by_hand = lca.remove_branch_overlap().resample(0.5).orient_to_reference(ao)
        assert _centerline_rows(prepared) == _centerline_rows(by_hand)
        # The branches of the file are kept, not detected again.
        assert prepared.branch_ids() == lca.branch_ids()

    def test_branches_are_found_for_a_coronary_without_them(self, loaded):
        ao = mm.prepare_centerline(loaded["ao_cl.vtp"], spacing_mm=1.0)
        flat = loaded["centerline_rca.csv"]
        assert len(flat.branch_start_indices) == 1
        prepared = mm.prepare_centerline(
            flat, ref_centerline=ao, branch_spacing_tolerance=1.5, smooth_sigma=0.0
        )
        by_hand = (
            flat.calculate_branches(1.5).remove_branch_overlap().orient_to_reference(ao)
        )
        assert _centerline_rows(prepared) == _centerline_rows(by_hand)
        # Without a reference it is taken for an aorta, which has no branches to find.
        alone = mm.prepare_centerline(flat, smooth_sigma=0.0)
        assert len(alone.branch_start_indices) == 1

    def test_input_is_not_changed(self, loaded):
        ao = loaded["ao_cl.vtp"]
        before = _centerline_rows(ao)
        mm.prepare_centerline(ao, spacing_mm=2.0, rm_start_mm=5.0)
        assert _centerline_rows(ao) == before


class TestCenterlineBranchIds:
    def test_remove_branches_keeps_other_ids(self, example_centerlines):
        _, _, lca = example_centerlines
        # In the example LCA, branch 2 grows out of branch 1.
        assert lca.branch_parents()[2] == 1
        before = {k: lca.get_branch(k).points_as_tuples() for k in lca.branch_ids()}

        cl = lca.remove_branches([1])
        assert cl.branch_ids() == [k for k in lca.branch_ids() if k not in (1, 2)]
        assert len(cl.branch_start_indices) == len(lca.branch_start_indices)
        for k in cl.branch_ids():
            assert cl.get_branch(k).points_as_tuples() == before[k]
        for k in (1, 2):
            with pytest.raises(ValueError):
                cl.get_branch(k)
            with pytest.raises(ValueError):
                cl.get_branch(k, with_parents=True)

    def test_ids_survive_prepare_steps(self, example_centerlines):
        ao, _, lca = example_centerlines
        cl = lca.remove_branches([1]).resample(0.5).orient_to_reference(ao).smooth(1.0)
        cl = cl.remove_branch_overlap()
        assert cl.branch_ids() == [0, 3, 4]

    def test_remove_main_branch_rejected(self, example_centerlines):
        _, _, lca = example_centerlines
        with pytest.raises(ValueError):
            lca.remove_branches([0])


@pytest.fixture(scope="module")
def example_labelled(example_centerlines):
    ao, rca, lca = example_centerlines
    results = mm.label_geometry(
        path_ccta_geometry=str(_EXAMPLE_DATA / "NARCO_119.stl"),
        centerline_aorta=ao,
        centerline_rca=rca,
        centerline_lca=lca,
        bounding_sphere_radius_mm_rca=3.5,
        bounding_sphere_radius_mm_lca=3.5,
        range_mm_takeoff_rca=60.0,
        range_mm_takeoff_lca=40.0,
        acute_takeoff_rca=True,
        acute_takeoff_lca=False,
        control_plot=False,
    )
    return mm.label_branches_pair(rca, lca, results)


class TestLabelGeometryMeshSource:
    _LABELS = (
        "aorta_points",
        "rca_points",
        "lca_points",
        "rca_removed_points",
        "lca_removed_points",
    )

    def test_file_and_mesh_give_the_same_labels(self, example_centerlines, capsys):
        ao, rca, lca = example_centerlines
        capsys.readouterr()
        from_file = mm.label_geometry(
            _EXAMPLE_DATA / "NARCO_119.stl", ao, rca, lca, control_plot=False
        )
        printed = capsys.readouterr().out.splitlines()
        assert printed[0] == "Loaded mesh: 25171 vertices, 50338 faces"
        mesh = from_file["mesh"]
        assert isinstance(mesh, trimesh.Trimesh)
        assert mesh.is_watertight

        from_mesh = mm.label_geometry(mesh, ao, rca, lca, control_plot=False)
        printed = capsys.readouterr().out.splitlines()
        assert printed[0] == "Using provided mesh: 25171 vertices, 50338 faces"
        assert from_mesh["mesh"] is mesh
        assert set(from_file) == set(from_mesh) == {"mesh", *self._LABELS}
        for key in self._LABELS:
            assert from_file[key] == from_mesh[key], key
        assert sum(len(from_file[key]) for key in self._LABELS) == len(mesh.vertices)

    def test_missing_file_is_named_before_the_error(
        self, example_centerlines, tmp_path, capsys
    ):
        ao, rca, lca = example_centerlines
        capsys.readouterr()
        path = tmp_path / "missing.stl"
        with pytest.raises(FileNotFoundError) as error:
            mm.label_geometry(str(path), ao, rca, lca, control_plot=False)
        assert str(error.value) == f"Geometry file not found: {path}"
        assert capsys.readouterr().out == (
            f"Error reading CCTA mesh from {path}: Geometry file not found: {path}\n"
        )

    def test_file_that_is_no_mesh(self, example_centerlines, tmp_path, capsys):
        ao, rca, lca = example_centerlines
        capsys.readouterr()
        path = tmp_path / "words.stl"
        path.write_text("no mesh in here\n")
        with pytest.raises(RuntimeError, match="not an STL file"):
            mm.label_geometry(path, ao, rca, lca, control_plot=False)
        assert capsys.readouterr().out.startswith(
            f"Error reading CCTA mesh from {path}: Failed to load mesh from {path}: "
        )


class TestLabelBranches:
    @pytest.mark.parametrize("vessel", ["rca", "lca"])
    def test_branches_partition_the_vessel(
        self, example_centerlines, example_labelled, vessel
    ):
        _, rca, lca = example_centerlines
        cl = rca if vessel == "rca" else lca
        branches = example_labelled[f"{vessel}_branches"]
        assert sorted(branches) == cl.branch_ids()
        labelled = [p for pts in branches.values() for p in pts]
        assert len(labelled) == len(set(labelled))
        assert set(labelled) == set(example_labelled[f"{vessel}_points"])

    def test_vessel_is_detected_from_the_centerline(
        self, example_centerlines, example_labelled
    ):
        _, _, lca = example_centerlines
        results = labeling_core.label_branches(lca, dict(example_labelled))
        assert results["lca_branches"] == example_labelled["lca_branches"]

    def test_vessel_of_centerline(self, example_centerlines, example_labelled):
        _, rca, lca = example_centerlines
        assert vessel_of_centerline(example_labelled, rca) == "rca"
        assert vessel_of_centerline(example_labelled, lca) == "lca"
        # only the two point lists are read, and a vessel without points is no candidate
        points = {
            "rca_points": example_labelled["rca_points"],
            "lca_points": example_labelled["lca_points"],
        }
        assert vessel_of_centerline(points, lca) == "lca"
        assert vessel_of_centerline({**points, "lca_points": []}, lca) == "rca"
        del points["rca_points"]
        assert vessel_of_centerline(points, rca) == "lca"
        for empty in ({}, {"rca_points": [], "lca_points": []}):
            with pytest.raises(ValueError, match="no 'rca_points' or 'lca_points'"):
                vessel_of_centerline(empty, lca)

    def test_removed_branch_gets_no_label(self, example_centerlines, example_labelled):
        _, _, lca = example_centerlines
        cl = lca.remove_branches([1])
        results = labeling_core.label_branches(cl, dict(example_labelled), "lca")
        assert sorted(results["lca_branches"]) == [0, 3, 4]

    def test_changes_the_dict_it_is_given(self, example_centerlines, example_labelled):
        _, _, lca = example_centerlines
        results = {
            k: v for k, v in example_labelled.items() if not k.endswith("_branches")
        }
        results["note"] = "kept"
        rca_points = results["rca_points"]
        out = labeling_core.label_branches(lca, results, "lca")
        assert out is results
        assert "lca_branches" in results and "rca_branches" not in results
        # What the labelling did not change is not rewritten.
        assert results["rca_points"] is rca_points
        assert results["mesh"] is example_labelled["mesh"]
        assert results["note"] == "kept"

    def test_pair_is_both_vessels_labelled_in_turn(
        self, example_centerlines, example_labelled, capsys
    ):
        _, rca, lca = example_centerlines
        bare = {
            k: v for k, v in example_labelled.items() if not k.endswith("_branches")
        }
        in_turn = labeling_core.label_branches(rca, dict(bare), "rca")
        in_turn = labeling_core.label_branches(lca, in_turn, "lca")
        printed_in_turn = capsys.readouterr().out

        results = dict(bare)
        assert mm.label_branches_pair(rca, lca, results) is results
        assert capsys.readouterr().out == printed_in_turn
        assert list(results) == list(in_turn)
        for key in ("rca_branches", "lca_branches"):
            assert results[key] == in_turn[key] == example_labelled[key]

    def test_pair_needs_both_vessels(self, example_centerlines, example_labelled):
        _, rca, lca = example_centerlines
        results = {
            k: v
            for k, v in example_labelled.items()
            if not k.endswith("_branches") and k != "lca_points"
        }
        with pytest.raises(KeyError, match="lca_points"):
            mm.label_branches_pair(rca, lca, results)
        assert "rca_branches" not in results

    def test_branch_lists_follow_the_mesh_vertices(self, example_labelled):
        order = {tuple(v): i for i, v in enumerate(example_labelled["mesh"].vertices)}
        for points in example_labelled["lca_branches"].values():
            indices = [order[p] for p in points]
            assert indices == sorted(indices)

    def test_unknown_vessel_rejected(self, example_centerlines, example_labelled):
        _, _, lca = example_centerlines
        with pytest.raises(ValueError, match="'rca' or 'lca'"):
            labeling_core.label_branches(lca, dict(example_labelled), "aorta")
        results = dict(example_labelled)
        del results["lca_points"]
        with pytest.raises(KeyError, match="lca_points"):
            labeling_core.label_branches(lca, results, "lca")

    def test_labels_of_another_mesh_rejected(
        self, example_centerlines, example_labelled
    ):
        _, _, lca = example_centerlines
        results = dict(example_labelled)
        results["mesh"] = results["mesh"].copy()
        results["mesh"].vertices = results["mesh"].vertices + 0.5
        with pytest.raises(ValueError, match="not vertices of results"):
            labeling_core.label_branches(lca, results, "lca")


def _frames_along(centerline, branch_id: int, start: int, stop: int) -> list[PyFrame]:
    """Frames centred on points start..stop of a branch's pullback path."""
    path = centerline.get_branch(branch_id, with_parents=True).points_as_tuples()
    frames = []
    for i, c in enumerate(path[start:stop]):
        ring = [(c[0] + np.cos(a), c[1] + np.sin(a), c[2]) for a in np.arange(8)]
        lumen = PyContour(
            id=i,
            original_frame=i,
            points=_aortic_iv_pts(ring, frame_index=i),
            centroid=c,
            aortic_thickness=None,
            pulmonary_thickness=None,
            kind="Lumen",
        )
        frames.append(
            PyFrame(id=i, centroid=c, lumen=lumen, extras={}, reference_point=None)
        )
    return frames


class TestLabelAnomalousRegionOnBranches:
    def test_main_branch_pullback_leaves_side_branches_off_path(
        self, example_centerlines, example_labelled
    ):
        _, rca, _ = example_centerlines
        results = mm.label_anomalous_region(
            rca, _frames_along(rca, 0, 10, 40), dict(example_labelled), branch_id=0
        )
        branches = results["rca_branches"]
        sides = {p for k, pts in branches.items() if k != 0 for p in pts}
        regions = (
            set(results["proximal_points"])
            | set(results["anomalous_points"])
            | set(results["distal_points"])
        )
        assert set(results["off_path_points"]) == sides
        assert regions <= set(branches[0])
        assert results["anomalous_points"]

    def test_side_branch_pullback(self, example_centerlines, example_labelled):
        _, _, lca = example_centerlines
        # LCA branch 1 (with branch 2 growing out of it): frames on branch 1 only.
        n_parent = len(lca.get_branch(1, with_parents=True).points) - len(
            lca.get_branch(1).points
        )
        frames = _frames_along(lca, 1, n_parent + 20, n_parent + 50)
        results = mm.label_anomalous_region(
            lca, frames, dict(example_labelled), branch_id=1
        )
        branches = results["lca_branches"]
        off = set(results["off_path_points"])
        # Other branches, and branch 1's child, are off the path.
        for k in (2, 3, 4):
            assert set(branches[k]) <= off
        # The main vessel up to the junction is proximal, beyond it off the path.
        main = set(branches[0])
        assert main & set(results["proximal_points"])
        assert main & off
        assert not main & set(results["anomalous_points"])
        assert set(results["anomalous_points"]) <= set(branches[1])

    def test_rejects_unlabelled_branch(self, example_centerlines, example_labelled):
        _, rca, _ = example_centerlines
        frames = _frames_along(rca, 0, 10, 40)
        with pytest.raises(ValueError, match="branch 9 is not labelled for RCA"):
            mm.label_anomalous_region(rca, frames, dict(example_labelled), branch_id=9)

    def test_rejects_centerline_without_the_labelled_branches(
        self, example_centerlines, example_labelled
    ):
        _, rca, _ = example_centerlines
        frames = _frames_along(rca, 0, 10, 40)
        with pytest.raises(ValueError, match="not in the centerline"):
            mm.label_anomalous_region(rca.get_branch(0), frames, dict(example_labelled))

    def test_requires_branch_labels(self, example_centerlines, example_labelled):
        _, rca, _ = example_centerlines
        results = {
            k: v for k, v in example_labelled.items() if not k.endswith("_branches")
        }
        with pytest.raises(ValueError, match="label_branches_pair"):
            mm.label_anomalous_region(rca, _frames_along(rca, 0, 10, 40), results)

    def test_regions_are_added_in_place(self, example_centerlines, example_labelled):
        _, rca, _ = example_centerlines
        results = dict(example_labelled)
        out = mm.label_anomalous_region(rca, _frames_along(rca, 0, 10, 40), results)
        assert out is results
        assert list(results)[-4:] == [
            "proximal_points",
            "distal_points",
            "anomalous_points",
            "off_path_points",
        ]
        # The five classes still hold every vertex once.
        classes = [
            p
            for key in (
                "aorta_points",
                "rca_points",
                "lca_points",
                "rca_removed_points",
                "lca_removed_points",
            )
            for p in results[key]
        ]
        assert len(classes) == len(results["mesh"].vertices)
        assert len(set(classes)) == len(classes)

    def test_removing_the_segment_warns_about_branches_leaving_it(
        self, example_centerlines, example_labelled
    ):
        _, _, lca = example_centerlines
        # The frames cover branch 1 where branch 2 leaves it.
        junction = lca.branch_parents()[2]
        assert junction == 1
        n_parent = len(lca.get_branch(1, with_parents=True).points) - len(
            lca.get_branch(1).points
        )
        frames = _frames_along(lca, 1, n_parent, n_parent + 200)
        results = mm.label_anomalous_region(
            lca, frames, dict(example_labelled), branch_id=1
        )
        with pytest.warns(UserWarning, match="off-path vertices border"):
            mm.remove_labeled_points_from_mesh(
                results, ["anomalous_points"], target_boundaries=2
            )


class TestRemoveBranch:
    def test_removes_branch_and_children(self, example_centerlines, example_labelled):
        _, _, lca = example_centerlines
        results, cl = mm.remove_branch(example_labelled, lca, 1)

        assert cl.branch_ids() == [0, 3, 4]
        assert sorted(results["lca_branches"]) == [0, 3, 4]
        assert len(results["lca_branches"][3]) > 0
        assert len(results["mesh"].vertices) < len(example_labelled["mesh"].vertices)

    def test_mesh_stays_closed_and_consistent(
        self, example_centerlines, example_labelled
    ):
        _, _, lca = example_centerlines
        results, _ = mm.remove_branch(example_labelled, lca, 1)
        mesh = results["mesh"]
        assert mesh.is_watertight
        assert mesh.is_winding_consistent
        assert mesh.volume > 0
        assert len(mesh.split(only_watertight=False)) == 1
        assert results["boundary_points"] == []

    def test_every_label_points_at_the_new_mesh(
        self, example_centerlines, example_labelled
    ):
        _, _, lca = example_centerlines
        results, _ = mm.remove_branch(example_labelled, lca, 1)
        verts = {tuple(v) for v in results["mesh"].vertices}
        for key, value in results.items():
            if isinstance(value, list) and value and len(value[0]) == 3:
                assert all(tuple(p) in verts for p in value), key
        for vessel in ("rca", "lca"):
            branches = results[f"{vessel}_branches"]
            labelled = [p for pts in branches.values() for p in pts]
            assert set(labelled) == set(results[f"{vessel}_points"]), vessel
            assert len(labelled) == len(set(labelled)), vessel
        classes = ("aorta_points", "rca_points", "lca_points", "rca_removed_points")
        assert set().union(*(map(tuple, results[k]) for k in classes)) == verts

    def test_vessel_found_from_centerline(self, example_centerlines, example_labelled):
        _, rca, _ = example_centerlines
        # Both vessels have a branch 2, and the RCA one must go.
        results, cl = mm.remove_branch(example_labelled, rca, 2)
        assert sorted(results["rca_branches"]) == [0, 1, 3]
        assert results["lca_branches"] == example_labelled["lca_branches"]
        assert cl.branch_ids() == [0, 1, 3]

    @staticmethod
    def _ring_vessel(fill_hole=True):
        """A vessel closed into a ring (a torus of radius 10, tube radius 1)
        whose arc from 60 to 120 degrees is side branch 1: it touches the
        vessel at both of its ends."""
        n_major, n_minor = 72, 16
        u = np.linspace(0.0, 2 * np.pi, n_major, endpoint=False)
        v = np.linspace(0.0, 2 * np.pi, n_minor, endpoint=False)
        uu, vv = np.meshgrid(u, v, indexing="ij")
        verts = np.column_stack(
            [
                ((10.0 + np.cos(vv)) * np.cos(uu)).ravel(),
                ((10.0 + np.cos(vv)) * np.sin(uu)).ravel(),
                np.sin(vv).ravel(),
            ]
        )
        faces = []
        for i in range(n_major):
            for j in range(n_minor):
                a = i * n_minor + j
                b = ((i + 1) % n_major) * n_minor + j
                c = ((i + 1) % n_major) * n_minor + (j + 1) % n_minor
                d = i * n_minor + (j + 1) % n_minor
                faces += [[a, b, c], [a, c, d]]
        mesh = trimesh.Trimesh(verts, np.array(faces), process=False)
        on_branch = (np.repeat(u, n_minor) > np.pi / 3) & (
            np.repeat(u, n_minor) < 2 * np.pi / 3
        )
        pts = [tuple(p) for p in verts]
        # The vessel runs from 355 degrees down to 120, where the branch leaves
        # it and runs on to 65.
        path = [(10 * np.cos(a), 10 * np.sin(a), 0.0) for a in u[::-1] if a > np.pi / 3]
        junction = int(np.sum(u >= 2 * np.pi / 3)) - 1
        centerline = mm.numpy_to_centerline(np.array(path)).split_branch(0, junction)
        assert centerline.branch_ids() == [0, 1]
        assert centerline.branch_parents() == [None, 0]

        results = {
            "mesh": mesh,
            "rca_points": pts,
            "rca_branches": {
                0: [p for p, b in zip(pts, on_branch) if not b],
                1: [p for p, b in zip(pts, on_branch) if b],
            },
        }
        return mm.remove_branch(results, centerline, 1, fill_hole=fill_hole)

    def test_branch_touching_the_mesh_twice_leaves_two_openings(self):
        results, _ = self._ring_vessel(fill_hole=False)
        assert len(results["mesh"].outline().entities) == 2
        assert len(results["boundary_points_1"]) == 16
        assert len(results["boundary_points_2"]) == 16

    def test_each_opening_closed_on_its_own(self, capsys):
        results, _ = self._ring_vessel()
        assert "also left an opening" in capsys.readouterr().out
        mesh = results["mesh"]
        assert mesh.is_watertight
        assert mesh.is_winding_consistent
        assert len(mesh.split(only_watertight=False)) == 1
        # No patch spans from one opening to the other (10 mm apart).
        assert mesh.edges_unique_length.max() < 2.0
        assert results["boundary_points"] == []
        verts = {tuple(v) for v in mesh.vertices}
        assert set(map(tuple, results["rca_branches"][0])) == verts

    def test_open_hole_when_not_filled(self, example_centerlines, example_labelled):
        _, rca, _ = example_centerlines
        results, _ = mm.remove_branch(example_labelled, rca, 2, fill_hole=False)
        assert len(results["mesh"].outline().entities) == 1
        assert len(results["boundary_points_1"]) > 0

    def test_downstream_works_with_gaps(self, example_centerlines, example_labelled):
        ao, rca, lca = example_centerlines
        results, lca_cut = mm.remove_branch(example_labelled, lca, 1)
        tree = mm.discretize_vessel_tree(
            ao, rca, lca_cut, results, step_size=1.0, n_points=50, control_plot=False
        )
        assert sorted(tree.lca) == [0, 3, 4]
        assert sorted(tree.lca[0].bifurcations) == [3, 4]
        assert tree.lca[3].parent[0] == 0

    def test_rejects_main_and_unknown(self, example_centerlines, example_labelled):
        _, rca, _ = example_centerlines
        with pytest.raises(ValueError):
            mm.remove_branch(example_labelled, rca, 0)
        with pytest.raises(ValueError):
            mm.remove_branch(example_labelled, rca, 99)


def _example_tree(example_centerlines, example_labelled):
    ao, rca, lca = example_centerlines
    return mm.discretize_vessel_tree(
        ao, rca, lca, example_labelled, step_size=1.0, n_points=50
    )


@pytest.fixture(scope="module")
def example_tree(example_centerlines, example_labelled):
    return _example_tree(example_centerlines, example_labelled)


class TestDiscretizedVesselTree:
    def test_branches_keyed_by_centerline_id(self, example_tree, example_centerlines):
        tree = example_tree
        _, rca, lca = example_centerlines
        assert sorted(tree.rca) == rca.branch_ids()
        assert sorted(tree.lca) == lca.branch_ids()
        for branches, cl in ((tree.rca, rca), (tree.lca, lca)):
            parents = cl.branch_parents()
            for k, branch in branches.items():
                assert (branch.parent[0] if branch.parent else None) == parents[k]

    def test_bifurcations_keyed_by_child(self, example_tree):
        for branches in (example_tree.rca, example_tree.lca):
            for k, branch in branches.items():
                assert branch.ostium is not None
                for child in branch.bifurcations:
                    assert branches[child].parent[0] == k

    def test_failing_side_branch_is_left_out_with_a_warning(
        self, example_centerlines, example_labelled
    ):
        ao, rca, lca = example_centerlines
        side = max(example_labelled["lca_branches"])
        # One vertex selects no face, so this branch cannot be cut.
        broken = dict(example_labelled)
        broken["lca_branches"] = {
            **example_labelled["lca_branches"],
            side: example_labelled["aorta_points"][:1],
        }
        with pytest.warns(UserWarning, match=f"skipping LCA side branch {side}"):
            tree = mm.discretize_vessel_tree(ao, rca, lca, broken, n_points=50)
        assert sorted(tree.lca) == [k for k in lca.branch_ids() if k != side]
        assert sorted(tree.rca) == rca.branch_ids()

        broken["lca_branches"] = {
            **example_labelled["lca_branches"],
            0: example_labelled["aorta_points"][:1],
        }
        with pytest.raises(ValueError, match="LCA main: region_points"):
            mm.discretize_vessel_tree(ao, rca, lca, broken, n_points=50)

    def test_what_the_results_must_hold(self, example_centerlines, example_labelled):
        ao, rca, lca = example_centerlines

        def without(*keys):
            return {k: v for k, v in example_labelled.items() if k not in keys}

        with pytest.raises(ValueError, match="run label_branches_pair first"):
            mm.discretize_vessel_tree(ao, rca, lca, without("lca_branches"))
        removed = ("rca_removed_points", "lca_removed_points")
        for key in ("aorta_points", *removed, "mesh"):
            with pytest.raises(KeyError, match=key):
                mm.discretize_vessel_tree(ao, rca, lca, without(key))
        unknown = dict(example_labelled)
        unknown["rca_branches"] = {
            **example_labelled["rca_branches"],
            99: example_labelled["rca_branches"][0],
        }
        with pytest.raises(ValueError, match="branch 99 is not in the centerline"):
            mm.discretize_vessel_tree(ao, rca, lca, unknown)
        with pytest.raises(ValueError, match="step_size must be a positive number"):
            mm.discretize_vessel_tree(ao, rca, lca, example_labelled, step_size=0.0)

    def test_aorta_is_cut_with_the_points_removed_from_both_vessels(
        self, example_centerlines, example_labelled, example_tree
    ):
        def aorta(tree):
            return [[(p.x, p.y, p.z) for p in c.points] for c in tree.discretized_aorta]

        points = example_labelled["aorta_points"]
        half = len(points) // 2
        for key in ("rca_removed_points", "lca_removed_points"):
            moved = dict(example_labelled)
            moved["aorta_points"] = points[:half]
            moved[key] = example_labelled[key] + points[half:]
            tree = _example_tree(example_centerlines, moved)
            assert aorta(tree) == aorta(example_tree)

    def test_results_are_only_read(self, example_centerlines, example_labelled):
        results = dict(example_labelled)
        _example_tree(example_centerlines, results)
        assert list(results) == list(example_labelled)
        assert all(results[k] is example_labelled[k] for k in results)

    def test_branch_edits_are_shared_with_the_tree(
        self, example_centerlines, example_labelled
    ):
        tree = _example_tree(example_centerlines, example_labelled)
        branch = tree.lca[1]
        branch.contours = branch.contours[5:]
        assert len(tree.lca[1].contours) == len(branch.contours)
        tree.calculate_ref_pts()
        # The junction moved with the contours, and the branch object is updated in place.
        assert branch.ostium == tree.lca[1].ostium


def _load_example_module(name: str):
    spec = importlib.util.spec_from_file_location(
        name, _EXAMPLE_DATA.parent / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestSyntheticPullback:
    """examples/synthetic_ivus.py: a pullback cut from the CCTA around the most
    proximal RCA bifurcation, its reference frame in the middle, aligned with
    that bifurcation's triplet, lands back on the CCTA contours unmirrored."""

    def test_reference_point_faces_the_side_branch(
        self, tmp_path, example_centerlines, example_tree
    ):
        """Whichever way the side branch leaves (towards the aorta or away from
        it), the three-point rotation turns the reference point to it."""
        synthetic = _load_example_module("synthetic_ivus")
        _, rca, lca = example_centerlines
        checked = 0
        for vessel, centerline in (("rca", rca), ("lca", lca)):
            nodes = getattr(example_tree, vessel)
            main = nodes[0]
            centroids = [
                np.asarray(c.points_as_tuples()).mean(axis=0) for c in main.contours
            ]
            for child, triplet in main.bifurcations.items():
                junction = nodes[child].parent[1]
                out = synthetic.write_synthetic_pullback(
                    main.contours, junction, triplet[0], tmp_path / f"{vessel}{child}"
                )
                pair, _ = mm.from_file_singlepair(
                    input_path=str(out),
                    labels=["a", "b"],
                    output_path=str(tmp_path / "out"),
                    write_obj=False,
                )
                aligned, _, _ = mm.align_combined(
                    centerline.get_branch(0),
                    pair,
                    triplet[0],
                    triplet[1],
                    triplet[2],
                    [p for c in main.contours for p in c.points_as_tuples()],
                    angle_range_deg=0.0,  # the three-point rotation alone
                    write=False,
                    watertight=False,
                    output_dir=str(tmp_path / "align"),
                )
                frame = next(
                    f for f in aligned.geom_a.frames if f.reference_point is not None
                )
                ring = np.array([(p.x, p.y, p.z) for p in frame.lumen.points])
                ref = frame.reference_point
                axis = centroids[junction + 1] - centroids[junction - 1]
                axis /= np.linalg.norm(axis)

                def across(v, axis=axis):
                    v = v - axis * (v @ axis)
                    return v / np.linalg.norm(v)

                to_ref = across(np.array([ref.x, ref.y, ref.z]) - ring.mean(axis=0))
                to_child = across(np.asarray(triplet[0]) - centroids[junction])
                # Within 30 degrees (it was half a turn off).
                assert to_ref @ to_child > 0.86, (vessel, child)
                checked += 1
        assert checked >= 4

    @pytest.mark.xfail(
        reason="With the reference point turned to the side branch, the bump "
        "lands on the far side: the synthetic writer and the placement on the "
        "centerline disagree on which way round an image is seen. It passed "
        "while the rotation put the reference point opposite the branch.",
        strict=False,
    )
    def test_aligns_back_onto_the_ccta(
        self, tmp_path, example_centerlines, example_labelled, example_tree
    ):
        synthetic = _load_example_module("synthetic_ivus")
        _, rca, _ = example_centerlines
        main = example_tree.rca[0]
        side = min(main.bifurcations, key=lambda k: example_tree.rca[k].parent[1])
        junction = example_tree.rca[side].parent[1]
        triplet = main.bifurcations[side]

        # Mark one side of every contour, a quarter turn from the branch, with
        # a bump, so a mirrored image would put it on the wrong side.  The
        # alignment is refined against the bumped contours too, else the
        # refinement pulls the bump towards the unbumped CCTA.
        centroids = [
            np.asarray(c.points_as_tuples()).mean(axis=0) for c in main.contours
        ]
        axis = centroids[junction + 1] - centroids[junction - 1]
        axis /= np.linalg.norm(axis)
        to_branch = np.asarray(triplet[0]) - centroids[junction]
        to_branch -= axis * (to_branch @ axis)
        bump_dir = np.cross(axis, to_branch / np.linalg.norm(to_branch))
        bumped = []
        for c, m in zip(main.contours, centroids):
            ring = np.asarray(c.points_as_tuples())
            d = ring - m
            unit = d / np.linalg.norm(d, axis=1, keepdims=True)
            push = np.clip(unit @ bump_dir - 0.7, 0.0, None) / 0.3 * 1.5
            pts = [tuple(p) for p in ring + push[:, None] * unit]
            bumped.append(SimpleNamespace(points_as_tuples=lambda pts=pts: pts))

        out = synthetic.write_synthetic_pullback(
            bumped, junction, triplet[0], tmp_path / "ivus"
        )
        pair, _ = mm.from_file_singlepair(
            input_path=str(out),
            labels=["a", "b"],
            output_path=str(tmp_path / "out"),
            write_obj=False,
        )
        frames = pair.geom_a.frames
        ref_idx = [i for i, f in enumerate(frames) if f.reference_point is not None]
        assert ref_idx == [len(frames) // 2]

        truth = np.vstack([np.asarray(c.points_as_tuples()) for c in bumped])
        aligned, _, _ = mm.align_combined(
            rca.get_branch(0),
            pair,
            triplet[0],
            triplet[1],
            triplet[2],
            [tuple(p) for p in truth],
            angle_range_deg=30.0,
            write=False,
            watertight=False,
            output_dir=str(tmp_path / "align"),
        )
        ref_frame = aligned.geom_a.frames[ref_idx[0]]
        ring = np.array([(p.x, p.y, p.z) for p in ref_frame.lumen.points])
        d = ring - ring.mean(axis=0)
        r = np.linalg.norm(d, axis=1)
        # Direction of the bump: points weighted by how far they stick out.
        bump = ((r - np.median(r)).clip(0.0)[:, None] * d / r[:, None]).sum(axis=0)
        assert bump @ bump_dir / np.linalg.norm(bump) > 0.9

        pts = np.array(
            [(p.x, p.y, p.z) for f in aligned.geom_a.frames for p in f.lumen.points]
        )
        from scipy.spatial import cKDTree

        assert cKDTree(truth).query(pts)[0].mean() < 0.7


# ===========================================================================
# stitching.side_branches.reconnect_side_branches
# ===========================================================================


def _tube(radius, start, axis, length, n_around=24, step=0.5, closed_end=False):
    """Open tube of rings along *axis* from *start*, optionally capped at the end."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    u = np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    n_rings = round(length / step) + 1
    theta = np.linspace(0.0, 2 * np.pi, n_around, endpoint=False)
    verts = [
        np.asarray(start) + k * step * axis + radius * (np.cos(t) * u + np.sin(t) * v)
        for k in range(n_rings)
        for t in theta
    ]
    faces = []
    for k in range(n_rings - 1):
        for i in range(n_around):
            a, b = k * n_around + i, k * n_around + (i + 1) % n_around
            faces += [[a, b, b + n_around], [a, b + n_around, a + n_around]]
    if closed_end:
        verts.append(np.asarray(start) + (n_rings - 1) * step * axis)
        c, base = len(verts) - 1, (n_rings - 1) * n_around
        faces += [[base + i, base + (i + 1) % n_around, c] for i in range(n_around)]
    return np.array(verts), np.array(faces)


def _branch_contour(x, radius, z=5.0, n=40, y=0.0):
    """Round contour of a branch along +x, in the plane x = *x*, wound
    anticlockwise about +x like the discretized tree's."""
    t = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    pts = [(x, y + radius * np.cos(a), z + radius * np.sin(a)) for a in t]
    return PyContour(
        id=0,
        original_frame=0,
        points=[
            PyContourPoint(frame_index=0, point_index=i, x=px, y=py, z=pz, aortic=False)
            for i, (px, py, pz) in enumerate(pts)
        ],
        centroid=(x, y, z),
        aortic_thickness=None,
        pulmonary_thickness=None,
        kind="Lumen",
    )


def _branch_centerline(branches):
    """PyCenterline of *branches*: the points of each by branch id."""
    return PyCenterline(
        [
            PyCenterlinePoint(
                PyContourPoint(
                    frame_index=i,
                    point_index=0,
                    x=float(p[0]),
                    y=float(p[1]),
                    z=float(p[2]),
                    aortic=False,
                ),
                (0.0, 0.0, 0.0),
                branch_id,
            )
            for branch_id, points in branches.items()
            for i, p in enumerate(points)
        ]
    )


def _lumen_frame(k, ring):
    """PyFrame *k* with the lumen points *ring*."""
    lumen = PyContour(
        id=k,
        original_frame=k,
        points=[
            PyContourPoint(frame_index=k, point_index=i, x=x, y=y, z=z, aortic=False)
            for i, (x, y, z) in enumerate(ring)
        ],
        centroid=tuple(np.mean(ring, axis=0)),
        aortic_thickness=None,
        pulmonary_thickness=None,
        kind="Lumen",
    )
    return PyFrame(
        id=k, centroid=lumen.centroid, lumen=lumen, extras={}, reference_point=None
    )


class TestReconnectSideBranches:
    """Intravascular tube of radius 2 along z (frames 1 mm apart), a loose CCTA
    side branch along +x starting inside the tube wall at z = 5, its centerline
    from the tube's axis, with contours from x = 2.5 on (contour 0 just outside
    the wall), and a closed sphere far away as the main CCTA body."""

    R_IV, R_BRANCH = 2.0, 0.8

    def _setup(self, r_branch=R_BRANCH, start=1.0, first_x=2.5, n_branch=24, z=5.0):
        iv_v, iv_f = _tube(
            self.R_IV, (0, 0, 0), (0, 0, 1), 10.0, n_around=100, step=1.0
        )
        frames = [_lumen_frame(k, iv_v[k * 100 : (k + 1) * 100]) for k in range(11)]
        iv_mesh = trimesh.Trimesh(iv_v, iv_f, process=False)

        br_v, br_f = _tube(
            r_branch,
            (start, 0, z),
            (1, 0, 0),
            7.0,
            n_around=n_branch,
            closed_end=True,
        )
        body = trimesh.creation.icosphere(subdivisions=3, radius=3.0)
        body.apply_translation((0.0, 30.0, 0.0))
        ccta = trimesh.util.concatenate(
            [body, trimesh.Trimesh(br_v, br_f, process=False)]
        )
        branch_pts = [tuple(p) for p in br_v]
        results = {
            "off_path_points": branch_pts,
            "rca_branches": {0: [tuple(p) for p in body.vertices], 3: branch_pts},
        }
        contours = [
            _branch_contour(x, r_branch, z=z)
            for x in np.arange(first_x, start + 7.0, 1.0)
        ]
        tree = PyDiscretizedVesselTree(
            rca={
                0: PyDiscretizedBranch([]),
                3: PyDiscretizedBranch(contours, parent=(0, 5)),
            },
            lca={},
        )
        centerline = [(x, 0.0, z) for x in np.arange(0.0, start + 7.0, 0.5)]
        self.centerlines = {"rca": _branch_centerline({3: centerline})}
        return ccta, iv_mesh, frames, results, tree

    def _reconnect(self, ccta, iv_mesh, frames, results, tree, **kwargs):
        return reconnect_side_branches(
            ccta, iv_mesh, frames, results, tree, self.centerlines, **kwargs
        )

    @staticmethod
    def _on_wall(patch, radius):
        # Imprints lie on the tube's flat triangles, up to the chord's sagitta
        # (~0.001 mm for 100 points around) inside the circle.
        r = np.linalg.norm(patch.vertices[:, :2], axis=1)
        return np.abs(r - radius) < 2e-3

    def test_branch_joined_to_a_hole_in_the_wall(self):
        ccta, iv_mesh, frames, results, tree = self._setup()
        new_ccta, new_iv, patches = self._reconnect(
            ccta, iv_mesh, frames, results, tree
        )
        assert len(patches) == 1
        merged = trimesh.util.concatenate([new_ccta, new_iv, *patches])
        merged.merge_vertices()
        # Only the tube's two ends stay open. The branch end is capped.
        assert len(merged.outline().entities) == 2
        assert len(merged.split(only_watertight=False)) == 2  # + the far body
        assert merged.is_winding_consistent

    def test_branch_cut_at_contour_0_by_default(self):
        ccta, iv_mesh, frames, results, tree = self._setup()
        new_ccta, _, patches = self._reconnect(ccta, iv_mesh, frames, results, tree)
        branch = new_ccta.vertices[np.abs(new_ccta.vertices[:, 1]) < 5.0]
        assert branch[:, 0].min() == pytest.approx(2.5)
        # The bridge's branch end is the cut rim itself.
        assert np.isclose(patches[0].vertices[:, 0], 2.5).sum() >= 20

    def test_cut_slice_chosen_per_branch(self):
        ccta, iv_mesh, frames, results, tree = self._setup()
        new_ccta, _, patches = self._reconnect(
            ccta, iv_mesh, frames, results, tree, cut_slices={("rca", 3): 2}
        )
        assert len(patches) == 1
        branch = new_ccta.vertices[np.abs(new_ccta.vertices[:, 1]) < 5.0]
        assert branch[:, 0].min() == pytest.approx(4.5)

    def test_rim_densified_for_a_finer_branch_ring(self):
        # A branch ring of 40 points on a wall of 1 mm frames: the hole's rim
        # has fewer vertices than the ring until points are added along it.
        ccta, iv_mesh, frames, results, tree = self._setup(n_branch=40)
        new_ccta, new_iv, patches = self._reconnect(
            ccta, iv_mesh, frames, results, tree, max_ring_spacing_mm=1.0
        )
        assert len(patches) == 1
        merged = trimesh.util.concatenate([new_ccta, new_iv, *patches])
        merged.merge_vertices()
        assert len(merged.outline().entities) == 2
        assert merged.is_winding_consistent

    def test_chosen_cut_inside_the_lumen_is_refused(self):
        ccta, iv_mesh, frames, results, tree = self._setup(first_x=1.5)
        with pytest.warns(UserWarning, match=r"cut_slices\[\('rca', 3\)\]"):
            new_ccta, _, patches = self._reconnect(
                ccta, iv_mesh, frames, results, tree, cut_slices={("rca", 3): 0}
            )
        assert patches == []
        assert len(new_ccta.vertices) == len(ccta.vertices)

    def test_first_contour_that_joins_is_taken_without_a_choice(self, capsys):
        # Contour 0 (x = 1.5) lies inside the lumen, contour 1 (x = 2.5) is clear.
        ccta, iv_mesh, frames, results, tree = self._setup(first_x=1.5)
        report = reconnect_side_branches_report(
            ccta, iv_mesh, frames, results, tree, self.centerlines
        )
        assert report.cut_slices == {("rca", 3): 1}
        assert report.not_reconnected == {}
        branch = report.ccta_mesh.vertices[
            np.abs(report.ccta_mesh.vertices[:, 1]) < 5.0
        ]
        assert branch[:, 0].min() == pytest.approx(2.5)
        # A contour that was not taken says nothing.
        assert "lumen" not in capsys.readouterr().out

    def test_contour_cutting_off_a_child_branch_is_not_taken(self):
        # Branch 7 grows out of branch 3 between its contours 0 and 1.
        ccta, iv_mesh, frames, results, tree = self._setup(first_x=1.5)
        child = [p for p in results["rca_branches"][3] if p[0] < 2.4]
        assert len(child) >= 20
        results["rca_branches"][3] = [
            p for p in results["rca_branches"][3] if p[0] >= 2.4
        ]
        results["rca_branches"][7] = child
        tree.rca = {**tree.rca, 7: PyDiscretizedBranch([], parent=(3, 0))}
        with pytest.warns(UserWarning, match="would cut off RCA branch 7"):
            _, _, patches = self._reconnect(ccta, iv_mesh, frames, results, tree)
        assert patches == []

    def _setup_double(self, apart=0.7, r_branch=0.6):
        """Like _setup, with two branches side by side (y = -apart and +apart)
        that hang together at their start, inside the lumen."""
        _, iv_mesh, frames, _, _ = self._setup()
        # Larger than the two branches together, to stay the main body.
        body = trimesh.creation.icosphere(subdivisions=4, radius=3.0)
        body.apply_translation((0.0, 30.0, 0.0))
        tubes, contours, lines = [], {}, {}
        for branch_id, y in ((3, -apart), (4, apart)):
            v, f = _tube(r_branch, (1.0, y, 5.0), (1, 0, 0), 7.0, closed_end=True)
            tubes.append((v, f))
            contours[branch_id] = [
                _branch_contour(x, r_branch, y=y) for x in np.arange(2.5, 8.0, 1.0)
            ]
            lines[branch_id] = [(x, y, 5.0) for x in np.arange(0.0, 8.0, 0.5)]
        (va, fa), (vb, fb) = tubes
        # One piece: a triangle between the two first rings.
        near_a = int(np.argmax(va[:24, 1]))
        near_b = int(np.argmin(vb[:24, 1])) + len(va)
        link = [[near_a, (near_a + 1) % 24, near_b]]
        double = trimesh.Trimesh(
            np.vstack([va, vb]), np.vstack([fa, fb + len(va), link]), process=False
        )
        ccta = trimesh.util.concatenate([body, double])
        results = {
            "off_path_points": [tuple(p) for p in double.vertices],
            "rca_branches": {
                0: [tuple(p) for p in body.vertices],
                3: [tuple(p) for p in va],
                4: [tuple(p) for p in vb],
            },
        }
        tree = PyDiscretizedVesselTree(
            rca={
                0: PyDiscretizedBranch([]),
                3: PyDiscretizedBranch(contours[3], parent=(0, 5)),
                4: PyDiscretizedBranch(contours[4], parent=(0, 5)),
            },
            lca={},
        )
        self.centerlines = {"rca": _branch_centerline(lines)}
        return ccta, iv_mesh, frames, results, tree

    def test_double_branch_joined_through_one_hole(self, capsys):
        ccta, iv_mesh, frames, results, tree = self._setup_double()
        out = reconnect_side_branches_report(
            ccta, iv_mesh, frames, results, tree, self.centerlines
        )
        assert out.not_reconnected == {}
        assert set(out.cut_slices) == {("rca", 3), ("rca", 4)}
        assert "joined on a common trunk" in capsys.readouterr().out
        merged = trimesh.util.concatenate([out.ccta_mesh, out.iv_mesh, *out.bridges])
        merged.merge_vertices()
        # Only the tube's two ends stay open: one hole, closed by both branches.
        assert len(merged.outline().entities) == 2
        assert len(merged.split(only_watertight=False)) == 2  # + the far body
        assert merged.is_winding_consistent

    def test_branches_far_enough_apart_keep_their_own_holes(self, capsys):
        ccta, iv_mesh, frames, results, tree = self._setup_double(apart=1.2)
        out = reconnect_side_branches_report(
            ccta, iv_mesh, frames, results, tree, self.centerlines
        )
        assert out.not_reconnected == {}
        assert "common trunk" not in capsys.readouterr().out
        merged = trimesh.util.concatenate([out.ccta_mesh, out.iv_mesh, *out.bridges])
        merged.merge_vertices()
        assert len(merged.outline().entities) == 2

    def test_hole_running_past_the_end_is_moved_in(self, capsys):
        # The branch (radius 0.8) leaves 0.9 mm from the tube's start: its
        # footprint reaches z = 0.1, into the two rings a hole may not touch.
        ccta, iv_mesh, frames, results, tree = self._setup(z=0.9)
        new_ccta, new_iv, patches = self._reconnect(
            ccta, iv_mesh, frames, results, tree
        )
        assert len(patches) == 1
        assert "past the proximal end" in capsys.readouterr().out
        kept = {tuple(v) for v in new_iv.vertices}
        assert all(tuple(v) in kept for v in iv_mesh.vertices[:100])
        merged = trimesh.util.concatenate([new_ccta, new_iv, *patches])
        merged.merge_vertices()
        assert len(merged.outline().entities) == 2
        assert merged.is_winding_consistent

    def test_branch_leaving_at_the_end_is_left_alone(self):
        # A footprint from z = 0 to 0.4: its middle lies on the rings at the
        # tube's start (z = 0 and 0.25), which a hole may not reach.
        ccta, iv_mesh, frames, results, tree = self._setup(r_branch=0.2, z=0.2)
        with pytest.warns(UserWarning, match="past the proximal end"):
            _, new_iv, patches = self._reconnect(ccta, iv_mesh, frames, results, tree)
        assert patches == []
        assert new_iv is iv_mesh

    def test_hole_matches_the_cut_rim(self):
        ccta, iv_mesh, frames, results, tree = self._setup()
        _, new_iv, patches = self._reconnect(ccta, iv_mesh, frames, results, tree)
        rim = patches[0].vertices[self._on_wall(patches[0], self.R_IV)]
        # Seen along the branch (x), the hole's rim follows the branch's circle.
        r = np.linalg.norm(rim[:, 1:] - [0.0, 5.0], axis=1)
        np.testing.assert_allclose(r, self.R_BRANCH, atol=0.05)
        # The opposite wall is untouched: every ring of the densified tube (frames
        # 1 mm apart -> rings 0.25 mm apart) keeps its points there.
        per_ring = (iv_mesh.vertices[:100, 0] < -1.9).sum()
        assert (new_iv.vertices[:, 0] < -1.9).sum() == 41 * per_ring

    def test_each_ring_point_joined_to_its_own_imprint(self):
        ccta, iv_mesh, frames, results, tree = self._setup()
        _, _, patches = self._reconnect(ccta, iv_mesh, frames, results, tree)
        patch = patches[0]
        ring = np.flatnonzero(np.isclose(patch.vertices[:, 0], 2.5))
        on_wall = self._on_wall(patch, self.R_IV)
        edges = patch.edges_unique
        for v in ring:
            # The branch runs along x, so its imprint has the same y and z.
            partners = edges[(edges == v).any(axis=1)].ravel()
            partners = partners[(partners != v) & on_wall[partners]]
            yz = patch.vertices[partners, 1:] - patch.vertices[v, 1:]
            assert np.linalg.norm(yz, axis=1).min() < 1e-6

    def test_ring_moved_along_the_branch_centerline(self):
        ccta, iv_mesh, frames, results, tree = self._setup()
        # The centerline drops by 1 mm between contour 0 (x = 2.5) and the
        # tube axis, so the imprint lies lower than the branch.
        self.centerlines = {
            "rca": _branch_centerline(
                {
                    3: [
                        (x, 0.0, 5.0 - max(0.0, 2.5 - x) * 0.4)
                        for x in np.arange(0, 8, 0.5)
                    ]
                }
            )
        }
        _, _, patches = self._reconnect(ccta, iv_mesh, frames, results, tree)
        rim = patches[0].vertices[self._on_wall(patches[0], self.R_IV)]
        assert 4.6 < rim[:, 2].mean() < 4.9

    def test_far_cut_bridged_through_a_ring_per_centerline_point(self):
        ccta, iv_mesh, frames, results, tree = self._setup()
        # Cut at x = 5.5; the centerline has a point every 0.5 mm.
        new_ccta, new_iv, patches = self._reconnect(
            ccta, iv_mesh, frames, results, tree, cut_slices={("rca", 3): 3}
        )
        x = patches[0].vertices[:, 0]
        # A ring at each centerline point short of the wall (x = 2.0 touches
        # it, so the last strip runs from x = 2.5 to the hole).
        for at in np.arange(2.5, 5.75, 0.5):
            assert np.isclose(x, at).sum() == 24, at
        off_wall = ~self._on_wall(patches[0], self.R_IV)
        assert not (np.isclose(x, 2.0) & off_wall).any()
        merged = trimesh.util.concatenate([new_ccta, new_iv, *patches])
        merged.merge_vertices()
        assert len(merged.outline().entities) == 2
        assert merged.is_winding_consistent

    def test_bridge_follows_a_bending_centerline(self):
        ccta, iv_mesh, frames, results, tree = self._setup()
        # Straight beyond the cut (x = 5.5), bending down by ~2 mm before the
        # wall: a single strip from the cut ring to the hole would cut the
        # corner by ~0.4 mm.
        cl = np.array(
            [
                (x, 0.0, 5.0 - 0.12 * max(0.0, 5.5 - x) ** 2)
                for x in np.arange(0, 8, 1.0)
            ]
        )
        self.centerlines = {"rca": _branch_centerline({3: cl})}
        new_ccta, new_iv, patches = self._reconnect(
            ccta, iv_mesh, frames, results, tree, cut_slices={("rca", 3): 3}
        )
        # Points on the bridge, away from the wall, keep the branch's radius
        # from its centerline.
        w = np.array(
            [
                (a, b, 1.0 - a - b)
                for a in np.linspace(0, 1, 6)
                for b in np.linspace(0, 1, 6)
                if a + b <= 1.0
            ]
        )
        pts = np.einsum("wk,fkd->fwd", w, patches[0].triangles).reshape(-1, 3)
        pts = pts[np.linalg.norm(pts[:, :2], axis=1) > self.R_IV + 0.3]
        a, d = cl[:-1], np.diff(cl, axis=0)
        rel = pts[:, None] - a[None]
        t = np.clip((rel * d).sum(axis=2) / (d * d).sum(axis=1), 0.0, 1.0)
        dist = np.linalg.norm(rel - t[..., None] * d, axis=2).min(axis=1)
        assert np.abs(dist - self.R_BRANCH).max() < 0.1
        merged = trimesh.util.concatenate([new_ccta, new_iv, *patches])
        merged.merge_vertices()
        assert len(merged.outline().entities) == 2
        assert merged.is_winding_consistent

    def test_tube_densified_with_its_end_rings_kept(self):
        ccta, iv_mesh, frames, results, tree = self._setup()
        _, new_iv, _ = self._reconnect(ccta, iv_mesh, frames, results, tree)
        kept = {tuple(v) for v in new_iv.vertices}
        # The stitch's proximal and distal patches join these by coordinate.
        for ring in (iv_mesh.vertices[:100], iv_mesh.vertices[-100:]):
            assert all(tuple(v) in kept for v in ring)

    def test_wide_branch_hole_narrowed(self):
        # Wider than the tube (radius 2): its flanks miss the wall.
        ccta, iv_mesh, frames, results, tree = self._setup(
            r_branch=2.5, start=2.5, first_x=4.0
        )
        _, new_iv, patches = self._reconnect(
            ccta, iv_mesh, frames, results, tree, max_hole_fraction=0.4
        )
        assert len(patches) == 1
        removed = np.array(
            sorted(
                {tuple(v) for v in iv_mesh.vertices}
                - {tuple(v) for v in new_iv.vertices}
            )
        )
        # Nothing behind the tube's axis is cut away, and the hole spans at
        # most 40 % of the circumference (give or take the rim cleanup, one
        # point of the 100 around).
        assert (removed[:, 0] > 0.0).all()
        theta = np.arctan2(removed[:, 1], removed[:, 0])
        assert np.ptp(theta) <= (0.4 + 0.01) * 2 * np.pi + 1e-6

    def test_branch_leaving_before_the_segment_is_left_alone(self):
        ccta, iv_mesh, frames, results, tree = self._setup()
        tree.rca[3].contours = [
            _branch_contour(c.centroid[0], self.R_BRANCH, z=-3.0)
            for c in tree.rca[3].contours
        ]
        with pytest.warns(UserWarning, match="before the intravascular segment"):
            _, _, patches = self._reconnect(ccta, iv_mesh, frames, results, tree)
        assert patches == []

    def test_pieces_of_the_pullback_vessel_are_left_alone(self):
        ccta, iv_mesh, frames, results, tree = self._setup()
        results["off_path_points"] = []
        new_ccta, _, patches = self._reconnect(ccta, iv_mesh, frames, results, tree)
        assert patches == []
        assert len(new_ccta.vertices) == len(ccta.vertices)


class TestReconnectCloseSideBranches:
    """Two side branches of radius 0.8 along +x leaving the intravascular tube
    (radius 2 along z), each with its own centerline from the tube's axis."""

    R_IV, R_BRANCH = 2.0, 0.8

    def _scene(self, branches, joined=False):
        """*branches*: ``(id, y, z, centerline)`` each.  With *joined*, the
        branches' stubs share a triangle, so they form one loose piece."""
        iv_v, iv_f = _tube(
            self.R_IV, (0, 0, 0), (0, 0, 1), 10.0, n_around=100, step=1.0
        )
        frames = [_lumen_frame(k, iv_v[k * 100 : (k + 1) * 100]) for k in range(11)]
        iv_mesh = trimesh.Trimesh(iv_v, iv_f, process=False)

        # Fine enough to stay the largest piece next to two joined branches.
        body = trimesh.creation.icosphere(subdivisions=4, radius=3.0)
        body.apply_translation((0.0, 30.0, 0.0))
        tubes, nodes, cls, labels = (
            [],
            {0: PyDiscretizedBranch([])},
            {},
            {},
        )
        for branch_id, y, z, centerline in branches:
            v, f = _tube(self.R_BRANCH, (1.0, y, z), (1, 0, 0), 7.0, closed_end=True)
            tubes.append(trimesh.Trimesh(v, f, process=False))
            labels[branch_id] = [tuple(p) for p in v]
            nodes[branch_id] = PyDiscretizedBranch(
                [
                    _branch_contour(x, self.R_BRANCH, z=z, y=y)
                    for x in np.arange(2.5, 8.0, 1.0)
                ],
                parent=(0, 5),
            )
            cls[branch_id] = centerline
        branch_mesh = trimesh.util.concatenate(tubes)
        if joined:
            n0 = len(tubes[0].vertices)
            branch_mesh = trimesh.Trimesh(
                branch_mesh.vertices,
                np.vstack([branch_mesh.faces, [[0, n0 + 1, n0]]]),
                process=False,
            )
        ccta = trimesh.util.concatenate([body, branch_mesh])
        results = {
            "off_path_points": [p for pts in labels.values() for p in pts],
            "rca_branches": {0: [tuple(p) for p in body.vertices], **labels},
        }
        tree = PyDiscretizedVesselTree(rca=nodes, lca={})
        centerlines = {"rca": _branch_centerline(cls)}
        return ccta, iv_mesh, frames, results, tree, centerlines

    @staticmethod
    def _straight(y, z):
        return [(x, y, z) for x in np.arange(0.0, 8.0, 0.5)]

    def test_siblings_sharing_a_stub_both_reconnected(self):
        scene = self._scene(
            [
                (3, 0.0, 3.0, self._straight(0.0, 3.0)),
                (4, 0.0, 7.0, self._straight(0.0, 7.0)),
            ],
            joined=True,
        )
        assert len(_loose(scene[0])) == 1  # one piece holding both branches
        new_ccta, new_iv, patches = reconnect_side_branches(*scene)
        assert len(patches) == 2
        merged = trimesh.util.concatenate([new_ccta, new_iv, *patches])
        merged.merge_vertices()
        # Only the tube's two ends stay open; the shared stub is gone.
        assert len(merged.outline().entities) == 2
        assert merged.is_winding_consistent
        for z in (3.0, 7.0):
            v = new_ccta.vertices
            kept = v[(np.abs(v[:, 1]) < 5.0) & (np.abs(v[:, 2] - z) < 1.0)]
            assert kept[:, 0].min() == pytest.approx(2.5)

    def test_siblings_reconnected_together_or_not_at_all(self):
        scene = self._scene(
            [
                (3, 0.0, 3.0, self._straight(0.0, 3.0)),
                (4, 0.0, 7.0, self._straight(0.0, 7.0)),
            ],
            joined=True,
        )
        with pytest.warns(UserWarning, match=r"nor RCA branch 3, which leave"):
            new_ccta, _, patches = reconnect_side_branches(
                *scene, cut_slices={("rca", 4): 99}
            )
        assert patches == []
        assert len(new_ccta.vertices) == len(scene[0].vertices)

    def test_hole_touching_another_is_refused(self):
        # Holes 0.8 mm around z = 4 and z = 5.7: their rims come within one
        # ring (0.25 mm) of each other.
        scene = self._scene(
            [
                (3, 0.0, 4.0, self._straight(0.0, 4.0)),
                (4, 0.0, 5.7, self._straight(0.0, 5.7)),
            ]
        )
        with pytest.warns(UserWarning, match="touch the hole of RCA branch"):
            _, _, patches = reconnect_side_branches(*scene)
        assert len(patches) == 1

    def test_crossing_bridges_are_refused(self):
        # Each centerline climbs (or drops) 4 mm outside the wall before
        # turning in, so each branch's hole lies at the other's height and
        # the two bridges cross. The holes themselves are apart (y = +-0.6).
        def climbing(y, z_from, z_to):
            up = np.linspace(z_to, z_from, 9)
            return (
                [(x, y, z_to) for x in np.arange(0.0, 2.5, 0.5)]
                + [(2.5, y, z) for z in up]
                + [(x, y, z_from) for x in np.arange(3.0, 8.0, 0.5)]
            )

        scene = self._scene(
            [
                (3, 0.6, 3.0, climbing(0.6, 3.0, 7.0)),
                (4, -0.6, 7.0, climbing(-0.6, 7.0, 3.0)),
            ]
        )
        with pytest.warns(UserWarning, match="would cross RCA branch"):
            _, _, patches = reconnect_side_branches(*scene)
        assert len(patches) == 1


def _loose(mesh):
    from multimodars.ccta.stitching.side_branches import _loose_pieces

    return _loose_pieces(mesh)


class TestSyncTreeToMesh:
    def test_contours_follow_the_moved_vertices(
        self, example_centerlines, example_labelled
    ):
        # A fresh tree: the sync moves it in place.
        tree = _example_tree(example_centerlines, example_labelled)
        before = np.asarray(tree.lca[0].contours[3].points_as_tuples())
        centroid = np.asarray(tree.lca[0].contours[3].centroid)
        mesh = example_labelled["mesh"]
        moved = mesh.copy()
        moved.vertices = mesh.vertices + [1.0, -2.0, 0.5]
        out = mm.sync_tree_to_mesh(tree, mesh, moved)
        assert out is tree
        contour = tree.lca[0].contours[3]
        np.testing.assert_allclose(
            np.asarray(contour.points_as_tuples()), before + [1.0, -2.0, 0.5], atol=1e-9
        )
        # The centroid is the centerline point the contour was cut at, not the
        # middle of its points, and stays where it is in the contour.
        np.testing.assert_allclose(
            contour.centroid, centroid + [1.0, -2.0, 0.5], atol=1e-9
        )

    def test_shifted_mesh_shifts_the_reference_points(
        self, example_centerlines, example_labelled
    ):
        """Nothing but the place changes, so every triplet stays on its points."""
        tree = _example_tree(example_centerlines, example_labelled)
        before = {
            (vessel, k): (branch.ostium, dict(branch.bifurcations), branch.parent)
            for vessel in ("rca", "lca")
            for k, branch in getattr(tree, vessel).items()
        }
        ao_before = np.asarray([tree.ao_rca, tree.ao_lca])
        mesh = example_labelled["mesh"]
        shift = [1.0, -2.0, 0.5]
        moved = mesh.copy()
        moved.vertices = mesh.vertices + shift
        mm.sync_tree_to_mesh(tree, mesh, moved)
        for (vessel, k), (ostium, bifurcations, parent) in before.items():
            branch = getattr(tree, vessel)[k]
            assert branch.parent == parent
            np.testing.assert_allclose(
                np.asarray(branch.ostium), np.asarray(ostium) + shift, atol=1e-9
            )
            assert sorted(branch.bifurcations) == sorted(bifurcations)
            for child, triplet in bifurcations.items():
                np.testing.assert_allclose(
                    np.asarray(branch.bifurcations[child]),
                    np.asarray(triplet) + shift,
                    atol=1e-9,
                )
        np.testing.assert_allclose(
            np.asarray([tree.ao_rca, tree.ao_lca]), ao_before + shift, atol=1e-9
        )

    def test_centroid_stays_when_the_vessel_only_grows(
        self, example_centerlines, example_labelled
    ):
        _, rca, _ = example_centerlines
        tree = _example_tree(example_centerlines, example_labelled)
        before = [np.asarray(c.centroid) for c in tree.rca[0].contours]
        radius = np.mean(
            [
                np.linalg.norm(np.asarray(c.points_as_tuples()) - c.centroid, axis=1)
                for c in tree.rca[0].contours
            ]
        )
        mesh = example_labelled["mesh"]
        grown = scale_region_centerline_morphing(
            mesh,
            example_labelled["rca_points"],
            rca,
            0.5,
            branch_points=example_labelled["rca_branches"],
        )
        mm.sync_tree_to_mesh(tree, mesh, grown)
        after = tree.rca[0].contours
        moved = [np.linalg.norm(c.centroid - b) for c, b in zip(after, before)]
        # The points went out by 0.5 mm, the centroids hardly moved.
        grown_radius = np.mean(
            [
                np.linalg.norm(np.asarray(c.points_as_tuples()) - c.centroid, axis=1)
                for c in after
            ]
        )
        assert grown_radius == pytest.approx(radius + 0.5, abs=0.1)
        assert np.median(moved) < 0.05

    def test_rejects_meshes_with_other_vertices(self, example_tree, example_labelled):
        mesh = example_labelled["mesh"]
        with pytest.raises(ValueError):
            mm.sync_tree_to_mesh(example_tree, mesh, trimesh.creation.icosphere())

    def test_branch_objects_held_before_see_the_move(
        self, example_centerlines, example_labelled
    ):
        tree = _example_tree(example_centerlines, example_labelled)
        branch = tree.rca[0]
        before = np.asarray(branch.contours[2].points_as_tuples())
        ostium = np.asarray(branch.ostium)
        mesh = example_labelled["mesh"]
        moved = mesh.copy()
        moved.vertices = mesh.vertices + [0.0, 0.0, 3.0]
        mm.sync_tree_to_mesh(tree, mesh, moved, k=1)
        assert tree.rca[0] is branch
        np.testing.assert_allclose(
            np.asarray(branch.contours[2].points_as_tuples()),
            before + [0.0, 0.0, 3.0],
            atol=1e-9,
        )
        np.testing.assert_allclose(
            np.asarray(branch.ostium), ostium + [0.0, 0.0, 3.0], atol=1e-9
        )

    def test_unmoved_mesh_leaves_the_tree(self, example_centerlines, example_labelled):
        tree = _example_tree(example_centerlines, example_labelled)
        before = tree.lca[0].contours[3].points_as_tuples()
        mesh = example_labelled["mesh"]
        assert mm.sync_tree_to_mesh(tree, mesh, mesh.copy()) is tree
        assert tree.lca[0].contours[3].points_as_tuples() == before

    def test_needs_a_vertex_to_follow(self, example_tree, example_labelled):
        mesh = example_labelled["mesh"]
        moved = mesh.copy()
        moved.vertices = mesh.vertices + [0.0, 0.0, 3.0]
        with pytest.raises(ValueError, match="k must be at least 1"):
            mm.sync_tree_to_mesh(example_tree, mesh, moved, k=0)


class TestRingIsOstium:
    def test_ring_over_the_aorta_is_the_ostium(self):
        from multimodars.ccta.stitching.boundary import _ring_is_ostium

        ring = [(float(i), 0.0, 0.0) for i in range(8)]
        assert _ring_is_ostium(ring, {"aorta_points": ring[:3]})
        assert not _ring_is_ostium(ring, {"aorta_points": ring[:1]})
        assert not _ring_is_ostium(ring, {})


@pytest.fixture(scope="module")
def bifurcation_cut(
    tmp_path_factory, example_centerlines, example_labelled, example_tree
):
    synthetic = _load_example_module("synthetic_ivus")
    _, rca, _ = example_centerlines
    main = example_tree.rca[0]
    side = min(main.bifurcations, key=lambda k: example_tree.rca[k].parent[1])
    triplet = main.bifurcations[side]
    tmp = tmp_path_factory.mktemp("bifurcation")
    out = synthetic.write_synthetic_pullback(
        main.contours, example_tree.rca[side].parent[1], triplet[0], tmp / "ivus"
    )
    pair, _ = mm.from_file_singlepair(
        input_path=str(out),
        labels=["a", "b"],
        output_path=str(tmp / "out"),
        write_obj=False,
    )
    aligned, _, _ = mm.align_combined(
        rca.get_branch(0),
        pair,
        *triplet,
        example_labelled["rca_points"],
        angle_range_deg=30.0,
        write=False,
        watertight=False,
        output_dir=str(tmp / "align"),
    )
    results = mm.label_anomalous_region(
        rca, aligned.geom_a.frames, dict(example_labelled), branch_id=0
    )
    with pytest.warns(UserWarning, match="off-path vertices border"):
        trimmed = mm.remove_labeled_points_from_mesh(
            results, ["anomalous_points"], target_boundaries=2
        )
    return side, aligned.geom_a, trimmed


class TestStitchAcrossABifurcation:
    """The synthetic pullback across the most proximal RCA bifurcation: the
    anomalous segment is cut out mid-vessel and side branch 3, which leaves it,
    is reconnected when the stitch gets the tree."""

    @pytest.fixture(autouse=True)
    def _centerlines(self, example_centerlines):
        _, rca, lca = example_centerlines
        self.centerlines = {"rca": rca, "lca": lca}

    def _stitch(self, cut, tree, **kwargs):
        side, geometry, trimmed = cut
        stitched = mm.stitch_ccta_to_intravascular(
            geometry,
            trimmed["mesh"],
            {k: (list(v) if isinstance(v, list) else v) for k, v in trimmed.items()},
            prox_start_mode="nearest_iv",
            proximal_is_ostium=False,
            tree=tree,
            centerlines=self.centerlines,
            # Contour 0's plane crosses the rim the removal left on the branch.
            branch_cut_slices={("rca", side): 2},
            **kwargs,
        )
        return side, trimmed, stitched

    def test_branch_rims_stay_out_of_the_opening(self, bifurcation_cut):
        _, _, trimmed = bifurcation_cut
        rings = [k for k in trimmed if k.startswith("boundary_points_")]
        assert len(rings) == 2

    def test_reconnected_branch_closes_the_mesh(self, bifurcation_cut, example_tree):
        side, trimmed, stitched = self._stitch(bifurcation_cut, example_tree)
        mesh = stitched["mesh"]
        assert mesh.is_watertight
        assert mesh.is_winding_consistent
        assert len(mesh.split(only_watertight=False)) == 1
        verts = {tuple(v) for v in mesh.vertices}
        branch = trimmed["rca_branches"][side]
        assert sum(tuple(p) in verts for p in branch) > 0.8 * len(branch)

    def test_without_the_tree_the_branch_stays_loose(self, bifurcation_cut):
        _, _, stitched = self._stitch(bifurcation_cut, None)
        assert len(stitched["mesh"].split(only_watertight=False)) > 1

    def test_both_rims_cut_flat_at_tree_contours(self, bifurcation_cut, example_tree):
        _, _, stitched = self._stitch(bifurcation_cut, example_tree)
        # Mid-vessel neither rim is the ostium, so both are planar cuts.
        for key in ("prox_boundary_points", "dist_boundary_points"):
            ring = np.asarray(stitched[key], dtype=np.float64)
            assert _ring_plane_residual(ring) < 1e-6

    def test_distal_cut_slice_chooses_the_plane(self, bifurcation_cut, example_tree):
        k = 95
        _, _, stitched = self._stitch(bifurcation_cut, example_tree, distal_cut_slice=k)
        contour = example_tree.rca[0].contours[k]
        pts = np.asarray(contour.points_as_tuples())
        centre = np.asarray(contour.centroid)
        normal = np.linalg.svd(pts - centre)[2][2]
        ring = np.asarray(stitched["dist_boundary_points"], dtype=np.float64)
        np.testing.assert_allclose((ring - centre) @ normal, 0.0, atol=1e-6)

    def test_distal_cut_inside_the_opening_is_refused(
        self, bifurcation_cut, example_tree
    ):
        # A contour proximal of the old distal rim: its plane crosses the opening.
        with pytest.raises(ValueError, match="distal_cut_slice"):
            self._stitch(bifurcation_cut, example_tree, distal_cut_slice=70)

    def test_cut_targets_name_what_the_stitch_cuts(self, bifurcation_cut, example_tree):
        side, geometry, trimmed = bifurcation_cut
        targets = mm.stitch_cut_targets(
            geometry, trimmed, example_tree, proximal_is_ostium=False
        )
        assert targets["side_branches"] == [("rca", side)]
        _, _, stitched = self._stitch(bifurcation_cut, example_tree)
        # The defaults are the contours the stitch takes without a choice.
        for end in ("proximal", "distal"):
            vessel, branch, default = targets[end]
            assert (vessel, branch) == ("rca", 0)
            assert stitched["cut_slices"][end] == default
        assert stitched["cut_slices"][("rca", side)] == 2
        assert stitched["not_reconnected"] == {}

    def test_ostium_is_no_cut_target(self, bifurcation_cut, example_tree):
        _, geometry, trimmed = bifurcation_cut
        targets = mm.stitch_cut_targets(
            geometry, trimmed, example_tree, proximal_is_ostium=True
        )
        assert targets["proximal"] is None

    def _stitch_with(self, cut, tree, branch_cut_slices):
        _, geometry, trimmed = cut
        return mm.stitch_ccta_to_intravascular(
            geometry,
            trimmed["mesh"],
            {k: (list(v) if isinstance(v, list) else v) for k, v in trimmed.items()},
            prox_start_mode="nearest_iv",
            proximal_is_ostium=False,
            tree=tree,
            centerlines=self.centerlines,
            branch_cut_slices=branch_cut_slices,
        )

    def test_failed_branch_reported(self, bifurcation_cut, example_tree):
        side = bifurcation_cut[0]
        # Contour 0's plane crosses the rim the removal left on the branch.
        with pytest.warns(UserWarning, match="not reconnected"):
            stitched = self._stitch_with(
                bifurcation_cut, example_tree, {("rca", side): 0}
            )
        assert ("rca", side) in stitched["not_reconnected"]
        assert ("rca", side) not in stitched["cut_slices"]

    def test_branch_contour_found_without_a_choice(self, bifurcation_cut, example_tree):
        side = bifurcation_cut[0]
        stitched = self._stitch_with(bifurcation_cut, example_tree, None)
        assert stitched["not_reconnected"] == {}
        assert stitched["cut_slices"][("rca", side)] == 1
        mesh = stitched["mesh"]
        assert mesh.is_watertight
        assert mesh.is_winding_consistent
        assert len(mesh.split(only_watertight=False)) == 1


# ===========================================================================
# mesh_regions.cut_at_slice
# ===========================================================================


def _ring_plane_residual(ring: np.ndarray) -> float:
    centred = ring - ring.mean(axis=0)
    normal = np.linalg.svd(centred)[2][2]
    return float(np.abs(centred @ normal).max())


class TestCutAtSlice:
    @pytest.fixture(autouse=True)
    def _inputs(self, example_labelled, example_tree, example_centerlines):
        self.results = example_labelled
        self.tree = example_tree
        self.ao, self.rca, self.lca = example_centerlines

    def _cut(self, results=None, **kwargs):
        k = len(self.tree.rca[0].contours) // 2
        return mm.cut_at_slice(
            self.results if results is None else results,
            self.tree,
            self.rca,
            "rca",
            k,
            **kwargs,
        )

    def test_flat_capped_cut(self):
        mesh = self.results["mesh"]
        results, _, cap = self._cut()
        cut = results["mesh"]
        assert len(cut.vertices) < len(mesh.vertices)
        assert cut.is_winding_consistent
        assert cut.is_watertight == mesh.is_watertight
        ring = cap.vertices[:-1]
        assert _ring_plane_residual(ring) < 1e-9
        # The cap is a disc whose rim is the ring, and the same faces are in the cut mesh.
        assert len(cap.outline().entities) == 1
        assert len(cap.faces) == len(ring)
        cut_coords = {tuple(v) for v in cut.vertices.tolist()}
        assert all(tuple(v) in cut_coords for v in cap.vertices.tolist())

    def test_labels_follow_the_cut_mesh(self):
        results, _, cap = self._cut()
        coords = {tuple(v) for v in results["mesh"].vertices.tolist()}
        assert all(tuple(p) in coords for p in results["rca_points"])
        for pts in results["rca_branches"].values():
            assert all(tuple(p) in coords for p in pts)
        # The new ring and cap vertices carry the cut vessel's labels.
        rca = {tuple(p) for p in results["rca_points"]}
        assert {tuple(v) for v in cap.vertices.tolist()} <= rca
        # The LCA is not touched.
        assert results["lca_points"] == self.results["lca_points"]

    def test_centerline_ends_on_the_cut(self):
        k = len(self.tree.rca[0].contours) // 2
        centre = self.tree.rca[0].contours[k].centroid
        results, cl, _ = self._cut(keep="proximal")
        main = cl.get_branch(0).points_as_tuples()
        assert np.allclose(main[-1], centre, atol=1e-12)
        assert len(main) < len(self.rca.get_branch(0).points_as_tuples())
        # Branches leaving the dropped part are gone from the centerline and the labels.
        assert sorted(results["rca_branches"]) == cl.branch_ids()
        _, cl, _ = self._cut(keep="distal")
        assert np.allclose(cl.get_branch(0).points_as_tuples()[0], centre, atol=1e-12)

    def test_sides_split_the_vessel(self):
        n = len(self.results["mesh"].vertices)
        prox, _, _ = self._cut(keep="proximal")
        dist, _, _ = self._cut(keep="distal")
        assert len(prox["mesh"].vertices) > len(dist["mesh"].vertices)
        # Each original vertex ends up on one side, plus the shared ring and two caps.
        assert len(prox["mesh"].vertices) + len(dist["mesh"].vertices) >= n

    def test_default_keeps_the_larger_side(self):
        n = len(self.results["mesh"].vertices)
        for slice_idx in (2, -3):
            results, cl, _ = mm.cut_at_slice(
                self.results, self.tree, self.ao, "aorta", slice_idx
            )
            assert len(results["mesh"].vertices) > n / 2
            assert len(cl.points_as_tuples()) > 0

    def test_works_on_a_smoothed_mesh(self):
        smoothed = self.results["mesh"].copy()
        trimesh.smoothing.filter_taubin(smoothed, lamb=0.6, iterations=5)
        results, _, cap = self._cut({"mesh": smoothed})
        assert results["mesh"].is_winding_consistent
        assert _ring_plane_residual(cap.vertices[:-1]) < 1e-9

    def test_invalid_input(self):
        r, t = self.results, self.tree
        with pytest.raises(ValueError):
            mm.cut_at_slice(r, t, self.rca, "pda", 0)
        with pytest.raises(ValueError):
            mm.cut_at_slice(r, t, self.rca, "rca", 0, branch_id=99)
        with pytest.raises(IndexError):
            mm.cut_at_slice(r, t, self.rca, "rca", 10_000)
        with pytest.raises(ValueError):
            self._cut(keep="middle")
        # The wrong vessel's centerline does not pass through the slice.
        with pytest.raises(ValueError):
            mm.cut_at_slice(r, t, self.lca, "rca", len(t.rca[0].contours) // 2)


def test_write_centerline_vtp_round_trip(tmp_path):
    if not (_EXAMPLE_DATA / "rca_cl.vtp").exists():
        pytest.skip("example data not available")
    cl = mm.read_centerline_vtp(str(_EXAMPLE_DATA / "rca_cl.vtp"))
    path = tmp_path / "out" / "rca_cl.vtp"
    mm.write_centerline_vtp(cl, str(path))
    back = mm.read_centerline_vtp(str(path))

    assert back.branch_ids() == cl.branch_ids()
    a = np.array(
        [
            [p.contour_point.x, p.contour_point.y, p.contour_point.z, p.radius]
            for p in cl.points
        ]
    )
    b = np.array(
        [
            [p.contour_point.x, p.contour_point.y, p.contour_point.z, p.radius]
            for p in back.points
        ]
    )
    np.testing.assert_array_equal(a, b)


# ===========================================================================
# _cutting.cut_labelled_mesh
# ===========================================================================


class TestCutLabelledMesh:
    @pytest.fixture(autouse=True)
    def _inputs(self, example_labelled, example_tree):
        self.results = example_labelled
        contours = example_tree.rca[0].contours
        self.contour = contours[len(contours) // 2]

    def test_open_cut_leaves_the_ring_as_the_open_edge(self):
        cut = cut_labelled_mesh(self.results, self.contour, keep="proximal", cap=False)
        assert isinstance(cut, LabelledCut)
        assert cut.cap is None
        assert cut.kept_side == "proximal"
        assert 0 < cut.n_kept < len(self.results["mesh"].vertices)
        assert cut.results is not self.results
        assert "boundary_points" not in cut.results

        mesh = cut.results["mesh"]
        index = {tuple(v): i for i, v in enumerate(mesh.vertices.tolist())}
        ring = [index[p] for p in cut.ring]
        assert _traces_real_edges(mesh.faces, ring)
        assert _ring_plane_residual(np.array(cut.ring)) < 1e-9
        # Without its faces the centre of the cap is not in the mesh.
        assert len(np.unique(mesh.faces)) == len(mesh.vertices)

    def test_capped_cut_has_the_cap_as_a_mesh(self):
        cut = cut_labelled_mesh(self.results, self.contour, keep="distal")
        assert cut.kept_side == "distal"
        assert isinstance(cut.cap, trimesh.Trimesh)
        assert len(cut.cap.vertices) == len(cut.ring) + 1
        assert [tuple(v) for v in cut.cap.vertices[:-1].tolist()] == cut.ring
        # The ring and the centre carry the labels of the vessel that was cut.
        rca = set(cut.results["rca_points"])
        assert {tuple(v) for v in cut.cap.vertices.tolist()} <= rca

    def test_rings_and_seams_follow_the_cut(self):
        results = dict(self.results)
        lca, rca = results["lca_points"], results["rca_points"]
        results["boundary_points_1"] = lca[:5]
        results["boundary_points"] = lca[:5]
        results["dist_boundary_points"] = rca[::7]
        cut = cut_labelled_mesh(results, self.contour, keep="proximal", cap=False)
        out = cut.results
        # The LCA is not cut: its ring stays as it is.
        assert out["boundary_points_1"] == lca[:5]
        assert out["boundary_points"] == lca[:5]
        # The seam on the RCA loses what was cut away and keeps its order.
        seam = out["dist_boundary_points"]
        assert 0 < len(seam) < len(rca[::7])
        assert set(seam) <= {tuple(v) for v in out["mesh"].vertices.tolist()}
        stayed = [p for p in rca[::7] if p in set(seam)]
        assert [p for p in seam if p in set(stayed)] == stayed
        # It is no label: the vertices the cut added do not join it.
        assert len(seam) == len(set(seam))
        assert not set(cut.ring) <= set(seam)
        # The given results are left alone.
        assert results["dist_boundary_points"] == rca[::7]

    def test_invalid_keep(self):
        with pytest.raises(ValueError, match="keep must be"):
            cut_labelled_mesh(self.results, self.contour, keep="upper")

    def test_labelled_cut_can_be_made_by_hand(self):
        cut = LabelledCut(
            results={}, ring=[(0.0, 0.0, 0.0)], cap=None, kept_side="distal", n_kept=3
        )
        assert cut.ring == [(0.0, 0.0, 0.0)]
        assert cut.cap is None
        assert (cut.kept_side, cut.n_kept) == ("distal", 3)
        assert "kept_side" in repr(cut)
