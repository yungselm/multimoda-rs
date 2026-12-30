"""The stitch: an aligned intravascular geometry is joined into the CCTA mesh
its segment was removed from.  The computation is in Rust
(``multimodars::ccta::stitching::stitch``)."""

from __future__ import annotations

from collections.abc import Mapping

import trimesh

from ...multimodars import PyCenterline, PyDiscretizedVesselTree, PyGeometry
from ...multimodars import stitch_cut_targets as _stitch_cut_targets
from ...multimodars import stitch_parts as _stitch_parts
from ...multimodars import stitch_rings as _stitch_rings

__all__ = [
    "_stitch_rings",
    "stitch_ccta_to_intravascular",
    "stitch_cut_targets",
]


def stitch_ccta_to_intravascular(
    iv_mesh: PyGeometry,
    mesh: trimesh.Trimesh,
    results: dict,
    n_points_iv_cont: int = 100,
    prox_start_mode: str = "nearest_iv",
    dist_start_mode: str = "nearest_iv",
    proximal_is_ostium: bool | None = None,
    clamp_overshoot: float = 0.5,
    boundary_point_ratio: float = 1.0,
    fillet_bulge: float = 0.0,
    fillet_layers: int = 2,
    seam_points_a: int = 2,
    seam_points_b: int = 4,
    tree: PyDiscretizedVesselTree | None = None,
    centerlines: Mapping[str, PyCenterline] | None = None,
    branch_cut_slices: dict[tuple[str, int], int] | None = None,
    proximal_cut_slice: int | None = None,
    distal_cut_slice: int | None = None,
) -> dict:
    """Stitch an aligned intravascular geometry into a CCTA mesh.

    Each of the two open boundary rings left in *mesh* by
    :func:`~multimodars.ccta.mesh_regions.remove_labeled_points_from_mesh`
    (with ``target_boundaries=2``) is joined to one end of the intravascular
    lumen by a triangulated patch.  Each ring is assigned to an end as a whole,
    by whichever pairing of rings to the proximal and distal frame centroids is
    closest overall.  The rings are conditioned first - flattened, smoothed,
    respaced and densified, with an ostial proximal ring also kept clear of the
    intravascular plane - and the result is merged into one surface and
    hole-filled, but not remeshed.

    With ``prox_start_mode="highest_z"`` and an ostial proximal ring the
    proximal ring is treated as a two-half ostium instead: its aorta-facing
    Half A is rebuilt from the ostial frame's own aorta-side contour, offset by
    the frame's ``aortic_thickness``, while its coronary-facing Half B keeps
    the CCTA's shape.  *seam_points_a*, *seam_points_b* and *fillet_bulge* only
    apply in this mode.

    Parameters
    ----------
    iv_mesh : PyGeometry
        Intravascular geometry aligned to the CCTA; ``frames[0]`` is the
        proximal (ostial) end and ``frames[-1]`` the distal end.
    mesh : trimesh.Trimesh
        CCTA mesh with the region to stitch over already removed, leaving two
        open boundary rings.
    results : dict
        Results dictionary from the removal step.  Needs the boundary rings
        (``"boundary_points_1"`` / ``"boundary_points_2"``, or the flat
        ``"boundary_points"``) and the ``"proximal_points"`` /
        ``"distal_points"`` lists; ``"aorta_points"`` steers the ostium
        correction with ``prox_start_mode="nearest_iv"``.  Updated in place.
    n_points_iv_cont : int, optional
        Points each intravascular contour is downsampled to before stitching
        (default 100).  Also sets the stitching resolution.
    prox_start_mode, dist_start_mode : {"nearest_iv", "highest_z"}, optional
        How index 0 of the proximal / distal boundary ring is chosen:
        ``"nearest_iv"`` (default) rotates to the point closest to
        intravascular point 0, ``"highest_z"`` to the point with the largest
        z-coordinate.  On an ostial proximal ring, ``"highest_z"`` also
        selects the two-half ostium.
    proximal_is_ostium : bool, optional
        Whether the proximal ring is the ostium on the aortic wall; only then
        are the ostium corrections applied.  ``None`` (default) decides from
        the ring: it is the ostium when at least a quarter of its points are
        ``"aorta_points"`` (the proximal region was removed up to the aorta),
        not when it lies inside the vessel (only the overlap was removed).
    clamp_overshoot : float, optional
        Minimum distance in mm every proximal boundary point is kept from the
        intravascular plane (default 0.5), and the fallback Half A offset when
        the ostial frame has no ``aortic_thickness``.  The clamp only runs
        when the boundary-ring plane and the intravascular plane are at least
        45° apart.
    boundary_point_ratio : float, optional
        Points the CCTA ring is densified to, as a fraction of
        *n_points_iv_cont* (default 1.0).  At 1.0 both rings have equal counts
        and the patch is a clean quad strip.
    fillet_bulge : float, optional
        Rounds the strip between the two-half ostium's Half A and the
        intravascular ring into an arc bulging away from the intravascular
        geometry, *fillet_bulge* times each strut's length high (default 0.0,
        a sharp direct strip).  Purely cosmetic - neither end of a strut
        moves.  It fades out along the seam arcs, so Half B and the distal
        seam stay direct strips.  Needs equal ring counts
        (``boundary_point_ratio=1.0``); without the two-half ostium it prints
        a warning and is ignored.
    fillet_layers : int, optional
        Intermediate rings each fillet arc is built from (default 2).
    tree : PyDiscretizedVesselTree, optional
        Discretized tree of the mesh before the removal, moved along with any
        scaling since (:func:`~multimodars.ccta.scaling.sync_tree_to_mesh`).
        With it, side branches that leave the removed segment (loose pieces of
        *mesh*, labelled ``"off_path_points"``) are cut at a contour and
        joined to a hole in the intravascular wall made by moving that cut
        rim back along the branch (see
        :func:`~multimodars.ccta.stitching.reconnect_side_branches`).  Without
        it they stay loose.
    centerlines : mapping of str to PyCenterline, optional
        Whole centerline of each vessel (``"rca"`` / ``"lca"``), the one
        *tree* was discretized with; needed with *tree*.  The cut side
        branches are moved back along them to the intravascular wall.
    branch_cut_slices : dict of (str, int) to int, optional
        Contour each side branch is cut at, by ``(vessel, branch_id)``.  For
        a branch not listed, the first contour that joins it is taken (see
        :func:`~multimodars.ccta.stitching.reconnect_side_branches`); the
        one taken is returned in ``"cut_slices"``.  Only used with *tree*.
    proximal_cut_slice, distal_cut_slice : int, optional
        With *tree*, the distal rim, and the proximal one unless it is the
        ostium, are not conditioned but replaced by a planar cut at a contour
        of the branch they lie on (see
        :func:`~multimodars.ccta.stitching.end_cuts.cut_clean_ends`).  These
        choose the contour (an index into the branch's contours); ``None``
        (default) takes the one nearest the opening with the whole old rim on
        the opening's side.
    seam_points_a, seam_points_b : int, optional
        How many Half A / Half B points either side of each of the two seams
        where the halves meet are replaced by a smooth arc (default 2 / 4).
        Counted on the CCTA ring as cut from the mesh, before densification.
        Everything outside those ranges stays in place, so Half A's
        mid-section keeps its offset; ``0`` / ``0`` leaves the seams sharp.

    Returns
    -------
    dict
        *results*, with ``"mesh"`` replaced by the stitched, hole-filled
        surface, ``"prox_boundary_points"`` / ``"dist_boundary_points"``
        holding the ordered rings that were stitched, ``"anomalous_points"``
        set to the intravascular lumen points, and ``"rca_points"`` rebuilt
        from those plus the proximal and distal points.  With *tree*, also
        ``"cut_slices"``, the contour each end (``"proximal"`` / ``"distal"``)
        and each reconnected side branch (``(vessel, branch_id)``) was cut at,
        and ``"not_reconnected"``, why each other side branch was left loose
        (by ``(vessel, branch_id)``).

    Raises
    ------
    ValueError
        If *results* holds fewer than two boundary rings, *tree* is given
        without *centerlines*, or a clean rim cannot be cut.
    """
    return _stitch_parts(
        iv_mesh,
        mesh,
        results,
        n_points_iv_cont,
        prox_start_mode,
        dist_start_mode,
        proximal_is_ostium,
        clamp_overshoot,
        boundary_point_ratio,
        fillet_bulge,
        fillet_layers,
        seam_points_a,
        seam_points_b,
        tree,
        centerlines,
        branch_cut_slices,
        proximal_cut_slice,
        distal_cut_slice,
    )[0]


def stitch_cut_targets(
    iv_mesh: PyGeometry,
    results: dict,
    tree: PyDiscretizedVesselTree,
    proximal_is_ostium: bool | None = None,
) -> dict:
    """What :func:`stitch_ccta_to_intravascular` with *tree* would cut, to
    choose its contours before stitching.

    Parameters are as for the stitch, *results* after
    :func:`~multimodars.remove_labeled_points_from_mesh`.

    Returns
    -------
    dict
        ``"distal"`` and ``"proximal"``: ``(vessel, branch_id, default)``, the
        branch whose contours *distal_cut_slice* / *proximal_cut_slice* index
        and the contour taken without them (``None`` if none has the whole rim
        on the opening's side).  ``"proximal"`` is ``None`` when the proximal
        rim is the ostium, which is not cut.  ``"side_branches"``: the
        ``(vessel, branch_id)`` keys of *branch_cut_slices* (without a
        choice the stitch takes the first contour that joins the branch).

    Raises
    ------
    ValueError
        If *results* holds fewer than two boundary rings, or a rim's vertices
        carry no branch label.
    """
    return _stitch_cut_targets(iv_mesh, results, tree, proximal_is_ostium)
