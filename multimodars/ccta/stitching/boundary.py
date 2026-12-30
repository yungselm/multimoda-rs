"""Boundary preparation for stitching: topology extraction and ring conditioning.

Cutting a labelled region out of a mesh leaves an open rim that later steps
stitch against. This module turns that rim into ordered vertex rings and
conditions each ring (flattening, smoothing, respacing, densifying, and
orienting) so it is ready to hand to :mod:`.core` for the actual stitch.

Two topology entry points, differing in whether they may modify the mesh:

* :func:`clean_open_boundary` - used while trimming.  Rejects rim vertices that
  cannot form a clean ring and reports them for deletion from the mesh, so the
  rings it returns really do trace the mesh's open edge.
* :func:`order_boundary_rings` - read-only.  Reports the rings the faces
  actually have, for inspection and debug views.

Everything runs in Rust (``src/ccta/regions/boundary.rs`` for the topology,
``src/ccta/stitching/boundary.rs`` for the conditioning).  The conditioning
functions are private; their names are kept here for the modules that still
call them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ...multimodars import adjust_start_point_by_z as _adjust_start_point_by_z
from ...multimodars import assign_rings_to_ends as _assign_rings_to_ends
from ...multimodars import blend_half_seams as _blend_half_seams
from ...multimodars import boundary_rings as _boundary_rings
from ...multimodars import carry_ring_weights as _carry_ring_weights
from ...multimodars import clean_open_boundary as _clean_open_boundary
from ...multimodars import condition_ostium_ring as _condition_ostium_ring
from ...multimodars import (
    condition_ostium_ring_two_half as _condition_ostium_ring_two_half,
)
from ...multimodars import densify_boundary as _densify_boundary
from ...multimodars import fit_open_spline_ring as _fit_open_spline_ring
from ...multimodars import (
    fix_ring_direction_by_distance as _fix_ring_direction_by_distance,
)
from ...multimodars import (
    fix_ring_direction_by_winding as _fix_ring_direction_by_winding,
)
from ...multimodars import open_boundary_edges as _open_boundary_edges
from ...multimodars import order_boundary_rings as _order_boundary_rings
from ...multimodars import order_points_list as _order_points_list
from ...multimodars import (
    prepare_prox_dist_boundary_pts as _prepare_prox_dist_boundary_pts,
)
from ...multimodars import redistribute_ring_evenly as _redistribute_ring_evenly
from ...multimodars import ring_calibre as _ring_calibre
from ...multimodars import ring_is_ostium as _ring_is_ostium
from ...multimodars import rotate_to_nearest_iv as _rotate_to_nearest_iv
from ...multimodars import (
    smooth_ring_preserving_size as _smooth_ring_preserving_size,
)
from ...multimodars import toward_aorta as _toward_aorta

if TYPE_CHECKING:
    import trimesh

__all__ = [
    "BOUNDARY_RING_PREFIX",
    "_adjust_start_point_by_z",
    "_assign_rings_to_ends",
    "_blend_half_seams",
    "_boundary_rings",
    "_carry_ring_weights",
    "_condition_ostium_ring",
    "_condition_ostium_ring_two_half",
    "_densify_boundary",
    "_fit_open_spline_ring",
    "_fix_ring_direction_by_distance",
    "_fix_ring_direction_by_winding",
    "_prepare_prox_dist_boundary_pts",
    "_redistribute_ring_evenly",
    "_ring_calibre",
    "_ring_is_ostium",
    "_rotate_to_nearest_iv",
    "_smooth_ring_preserving_size",
    "_toward_aorta",
    "clean_open_boundary",
    "open_boundary_edges",
    "order_boundary_rings",
    "order_points_list",
]

# Per-ring boundary keys: "boundary_points_1", "boundary_points_2", ...
BOUNDARY_RING_PREFIX = "boundary_points_"

# ---------------------------------------------------------------------------
# Topology entry points (run in Rust)
# ---------------------------------------------------------------------------


def open_boundary_edges(faces: np.ndarray) -> np.ndarray:
    """Return the open-boundary edges of *faces* (edges used by exactly one face).

    Parameters
    ----------
    faces : (F, 3) int array
        Triangle vertex indices.

    Returns
    -------
    (E, 2) int array
        Sorted vertex-index pairs, one per edge lying on the open rim, in
        ascending order.
    """
    return _open_boundary_edges(faces)


def order_boundary_rings(
    faces: np.ndarray,
    vertices: np.ndarray,
    seeds: set[int] | None = None,
    target_n: int | None = None,
) -> list[list[int]]:
    """Order the open boundary of *faces* into rings, without touching the mesh.

    Read-only counterpart to :func:`clean_open_boundary`: it reports the rings
    the faces actually have, so a debug view shows the real state of the mesh
    rather than an idealised one.  Hence *target_n* defaults to ``None`` - every
    ring found is reported and none are silently merged.

    Parameters
    ----------
    faces : (F, 3) int array
        Faces of the mesh whose rim is wanted.
    vertices : (V, 3) float array
        Vertex coordinates, used only when joining surplus rings.
    seeds : set[int], optional
        Only the connected rims containing one of these vertices are reported.
        When omitted every open boundary is reported.
    target_n : int, optional
        When given, reduce to this many rings.  ``None`` reports all of them.

    Returns
    -------
    list[list[int]]
        Ordered rings of vertex indices, largest first.  A ring starts at its
        lowest vertex and leaves it towards the lower of its two neighbours.
    """
    return _order_boundary_rings(faces, vertices, seeds, target_n)


def clean_open_boundary(
    faces: np.ndarray,
    vertices: np.ndarray,
    seeds: set[int],
    target_n: int | None = 1,
    despike_cos: float = 0.0,
    max_rounds: int = 64,
) -> tuple[set[int], list[list[int]]]:
    """Cull rim vertices that cannot form a clean ring, from the *mesh*.

    Every vertex this rejects - isolated stragglers, dangling hairs, pinch
    junctions, and sharp "bump" spikes - is returned for deletion from the mesh
    itself, not merely skipped in the ring list.  Dropping a vertex removes its
    faces and so exposes a new rim, hence the loop: each round re-derives the
    boundary from the surviving faces until nothing more is rejected.  This
    keeps the returned rings a faithful trace of the mesh's actual open edge.

    Parameters
    ----------
    faces : (F, 3) int array
        Faces surviving the labelled-region removal.
    vertices : (V, 3) float array
        Vertex coordinates (used for the spike angle test and ring joining).
    seeds : set[int]
        Vertices known to lie on the rim of interest, so unrelated open
        boundaries (e.g. the aorta inlet) are left alone.
    target_n : int or None
        Number of rings the rim should end up as; ``None`` keeps every ring.
    despike_cos : float
        A rim vertex whose two edges enclose an angle with a cosine above this
        is a spike.
    max_rounds : int
        Safety bound on the re-derivation loop.

    Returns
    -------
    (set[int], list[list[int]])
        Vertices to delete from the mesh, and the resulting ordered rings.
    """
    return _clean_open_boundary(
        faces, vertices, seeds, target_n, despike_cos, max_rounds
    )


# ---------------------------------------------------------------------------
# Ring ordering
# ---------------------------------------------------------------------------


def order_points_list(mesh: trimesh.Trimesh, points: list) -> list:
    """Order boundary points into a connected ring by walking mesh edges.

    Starting from the first point in *points*, the function follows edges to
    unvisited boundary neighbours (the lowest vertex index of them) until no
    further boundary neighbour can be reached.  If that does not visit every
    point, the points are ordered by their angle about their centroid in
    their best-fit plane instead.  Runs in Rust.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        The mesh whose edge connectivity is used for traversal.
    points : list of tuple
        Boundary point coordinates to order.

    Returns
    -------
    list of tuple
        The points reordered so that consecutive entries share a mesh edge.
        Points that are no vertices of *mesh* are left out, unless none is one.
    """
    return _order_points_list(mesh, points)
