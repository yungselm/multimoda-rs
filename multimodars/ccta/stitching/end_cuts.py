"""Clean rims for the stitch, cut at slices of the discretized tree.

Removing a segment from the CCTA mesh leaves a jagged rim at each end of the
opening, along the triangles the labels happened to cover.  Away from the
ostium, :func:`cut_clean_ends` replaces such a rim by a planar cut at one of
the vessel's contours in the discretized tree (the same cut as an outlet in
:func:`~multimodars.cut_at_slice`, left open), so the rim the intravascular end
frame is joined to is round and flat like the frame itself.  Everything between
the old rim and the plane is removed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...multimodars import cut_clean_ends as _cut_clean_ends
from ...multimodars import end_target as _end_target

if TYPE_CHECKING:
    import trimesh

    from ...multimodars import PyDiscretizedVesselTree


def cut_clean_ends(
    mesh: trimesh.Trimesh,
    results: dict,
    tree: PyDiscretizedVesselTree,
    prox_centroid: tuple[float, float, float],
    dist_centroid: tuple[float, float, float],
    proximal_is_ostium: bool | None,
    proximal_cut_slice: int | None = None,
    distal_cut_slice: int | None = None,
) -> tuple[trimesh.Trimesh, dict, dict[str, int], bool]:
    """Replace the distal rim, and the proximal one unless it is the ostium, by
    a planar cut at a contour of the vessel each rim lies on.

    The vessel (and branch) of a rim is the one most of its vertices are
    labelled with.  A rim's contour is *distal_cut_slice* /
    *proximal_cut_slice* (an index into that branch's contours), or by default
    the contour nearest the opening that has the whole rim on the opening's
    side: the first one distal of the distal rim, the last one proximal of the
    proximal rim.  The contour used is printed.

    Returns the cut mesh, *results* updated to it (the cut rims stored in
    place of the old ones), the contour each end was cut at (by
    ``"proximal"`` / ``"distal"``) and
    whether the proximal rim is the ostium (*proximal_is_ostium*, decided from
    the rim when ``None``).

    Raises
    ------
    ValueError
        If a rim's vertices carry no branch label, no contour has the whole rim
        on the opening's side, the cut fails, or it leaves part of the old rim
        behind.  The message names the argument to choose another contour
        with.
    """
    return _cut_clean_ends(
        mesh,
        results,
        tree,
        prox_centroid,
        dist_centroid,
        proximal_is_ostium,
        proximal_cut_slice,
        distal_cut_slice,
    )


def end_target(
    results: dict, tree: PyDiscretizedVesselTree, end: str, ring: list[tuple]
) -> tuple[str, int, int | None]:
    """``(vessel, branch id, default contour)`` the *end* rim *ring* is cut on.
    The default is ``None`` when no contour has the whole rim on the opening's
    side."""
    return _end_target(results, tree, end, ring)
