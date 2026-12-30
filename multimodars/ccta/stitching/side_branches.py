"""Reconnect side branches that leave the replaced segment to the intravascular wall.

When the anomalous segment is cut out of the CCTA mesh, a side branch leaving
it loses its junction: it stays in the mesh as a loose piece (see
:func:`~multimodars.label_anomalous_region`, which leaves such branches in
``"off_path_points"``).  :func:`reconnect_side_branches` joins every such piece
to the intravascular wall that replaces the segment:

1. The CCTA piece is cut at the plane of one of the branch's contours in the
   discretized tree, and everything between that plane and the parent vessel
   is removed.  The cut leaves a clean, planar rim.  Unless a contour is
   chosen, the first one from the parent outwards that joins the branch is
   taken: next to the parent the plane usually still crosses the junction.
2. That rim is carried back along the branch centerline to the branch's
   first point, one layer per centerline point, each turned to lie across
   the centerline there.  Where each rim point, followed from layer to
   layer, first crosses the intravascular wall gives the hole, and the wall
   inside it is removed.  A branch wider than the intravascular vessel is
   narrowed to at most *max_hole_fraction* of its circumference, and a hole
   running past an end of the intravascular segment is moved in, clear of
   the two rings at that end.  The hole's rim is snapped onto that outline,
   since the intravascular grid is coarse along the vessel (one ring per
   frame).
3. The cut rim is bridged to the hole through the layers short of the wall:
   a strip between each two consecutive layers, then one from the last layer
   to the hole's rim.  All come from the same contour and so have about the
   same shape, and the bridge follows the branch even where it bends.

The tree must match the mesh: after scaling the mesh, move it along with
:func:`~multimodars.ccta.scaling.sync_tree_to_mesh`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import trimesh

from ...multimodars import branch_path as _branch_path
from ...multimodars import loose_pieces as _loose_pieces
from ...multimodars import (
    reconnect_side_branches_report as _reconnect_side_branches_report,
)
from ...multimodars import side_branch_targets as _side_branch_targets
from ...multimodars import sweep_ring as _sweep_ring

if TYPE_CHECKING:
    from ...multimodars import PyCenterline, PyDiscretizedVesselTree, PyFrame

__all__ = [
    "Reconnection",
    "_branch_path",
    "_loose_pieces",
    "_sweep_ring",
    "reconnect_side_branches",
    "reconnect_side_branches_report",
    "side_branch_targets",
]


def reconnect_side_branches(
    ccta_mesh: trimesh.Trimesh,
    iv_mesh: trimesh.Trimesh,
    iv_frames: list[PyFrame],
    results: dict,
    tree: PyDiscretizedVesselTree,
    centerlines: Mapping[str, PyCenterline],
    cut_slices: dict[tuple[str, int], int] | None = None,
    max_hole_fraction: float = 0.5,
    max_ring_spacing_mm: float = 0.25,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh, list[trimesh.Trimesh]]:
    """Join loose CCTA side branches to the intravascular wall.

    Parameters
    ----------
    ccta_mesh : trimesh.Trimesh
        CCTA mesh with the segment removed.  A connected piece other than the
        largest, most of whose vertices are ``"off_path_points"``, is a side
        branch cut off by the removal.  Other pieces (e.g. the distal vessel,
        which the stitch joins) are left alone.
    iv_mesh : trimesh.Trimesh
        Intravascular lumen surface, one ring of vertices per frame (as built
        by ``geometry_to_trimesh`` from *iv_frames*).
    iv_frames : list of PyFrame
        The frames *iv_mesh* was built from, proximal to distal.
    results : dict
        Labelled results with the per-branch labels (``"rca_branches"`` /
        ``"lca_branches"``), naming the branch of each piece.
    tree : PyDiscretizedVesselTree
        Discretized tree of the mesh before the removal, synced to any scaling
        since.  A contour of each branch gives the cut plane.
    centerlines : mapping of str to PyCenterline
        Whole centerline of each vessel (``"rca"`` / ``"lca"``), the one
        *tree* was discretized with.  The cut rim is carried back along its
        branch's centerline, a layer at each point to the branch's first
        point (on the parent vessel), and the bridge runs through the layers.
    cut_slices : dict of (str, int) to int, optional
        Contour index each branch is cut at, by ``(vessel, branch_id)``
        (e.g. ``{("rca", 3): 2}``).  If that cut fails (the plane crosses the
        rim left by the removal, or a junction) or the cut rim reaches into
        the intravascular lumen, the branch is left loose with a warning
        naming the key to set; no other contour is tried.  For a branch not
        listed, its contours are tried from the first on (up to 20) and the
        first that joins the branch is taken; one that would cut off a branch
        growing out of it ends the search.
    max_hole_fraction : float, optional
        Largest share of the intravascular circumference a hole may span
        (default 0.5); a wider footprint is narrowed towards the branch side.
    max_ring_spacing_mm : float, optional
        The intravascular frames are often a millimetre or more apart, so a
        hole would cover a single ring.  Before cutting, rings are interpolated
        between the frames until they are at most this far apart (default
        0.25).  The surface stays the same and the end rings stay where they
        are, so the proximal and distal patches still join it.

    Returns
    -------
    (trimesh.Trimesh, trimesh.Trimesh, list of trimesh.Trimesh)
        The CCTA mesh with the pieces cut at their chosen contours, the
        intravascular mesh with the holes (densified, their rim vertices moved
        onto the imprints; *iv_mesh* itself when nothing is reconnected), and
        the bridging strips.  Vertices
        are shared by coordinate, so the parts join on ``merge_vertices``.
        A piece that cannot be reconnected is left as it is, with a warning.

    Notes
    -----
    Two branches leaving side by side can share a stub and so one loose
    piece; each is cut and joined on its own, and the piece is reconnected
    only if all of them can be.  Two of them whose holes would overlap (a
    double branch on one trunk) are joined through one hole instead: each is
    carried towards the wall until the two meet, there they run into one
    trunk ring around both, and the trunk is joined to the wall like a
    single branch.  Otherwise a branch is refused (with a warning naming
    the other branch) if its hole would overlap or touch another's (two rims
    keep at least one wall vertex between them), or if its bridge would cut
    through another branch or its bridge.

    A hole keeps clear of the two rings at each end of the intravascular
    segment (the end ring joins the stitch's patch, the next becomes the
    hole's rim).  A footprint running past them is moved in: ring points that
    missed the wall are brought to the furthest that met it, and the rest of
    that side is squeezed towards the footprint's middle, down to half its
    length.  A branch needing more than that is left loose.
    """
    out = reconnect_side_branches_report(
        ccta_mesh,
        iv_mesh,
        iv_frames,
        results,
        tree,
        centerlines,
        cut_slices=cut_slices,
        max_hole_fraction=max_hole_fraction,
        max_ring_spacing_mm=max_ring_spacing_mm,
    )
    return out.ccta_mesh, out.iv_mesh, out.bridges


@dataclass
class Reconnection:
    """What :func:`reconnect_side_branches_report` did."""

    #: The CCTA mesh with the joined pieces cut at their contours.
    ccta_mesh: trimesh.Trimesh
    #: The intravascular mesh with the holes.
    iv_mesh: trimesh.Trimesh
    #: The strips bridging each branch to its hole.
    bridges: list[trimesh.Trimesh]
    #: Contour each joined branch was cut at, by ``(vessel, branch_id)``.
    cut_slices: dict[tuple[str, int], int] = field(default_factory=dict)
    #: Why each branch was left loose, by ``(vessel, branch_id)``.
    not_reconnected: dict[tuple[str, int], str] = field(default_factory=dict)


def side_branch_targets(
    ccta_mesh: trimesh.Trimesh, results: dict, tree: PyDiscretizedVesselTree
) -> list[tuple[str, int]]:
    """``(vessel, branch_id)`` of every side branch the stitch would try to
    reconnect (the branches the loose ``"off_path_points"`` pieces of
    *ccta_mesh* start with), the keys of *cut_slices*."""
    return _side_branch_targets(ccta_mesh, results, tree)


def reconnect_side_branches_report(
    ccta_mesh: trimesh.Trimesh,
    iv_mesh: trimesh.Trimesh,
    iv_frames: list[PyFrame],
    results: dict,
    tree: PyDiscretizedVesselTree,
    centerlines: Mapping[str, PyCenterline],
    cut_slices: dict[tuple[str, int], int] | None = None,
    max_hole_fraction: float = 0.5,
    max_ring_spacing_mm: float = 0.25,
) -> Reconnection:
    """:func:`reconnect_side_branches`, also saying which contour each branch
    was cut at and why the others were left loose."""
    return Reconnection(
        *_reconnect_side_branches_report(
            ccta_mesh,
            iv_mesh,
            iv_frames,
            results,
            tree,
            centerlines,
            cut_slices,
            max_hole_fraction,
            max_ring_spacing_mm,
        )
    )
