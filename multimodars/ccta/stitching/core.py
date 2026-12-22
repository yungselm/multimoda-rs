from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import numpy as np
import trimesh

from ..._converters import geometry_to_trimesh
from ...multimodars import PyCenterline, PyDiscretizedVesselTree, PyGeometry
from .._results import map_point_lists
from .boundary import (
    _adjust_start_point_by_z,
    _assign_rings_to_ends,
    _boundary_rings,
    _carry_ring_weights,
    _fix_ring_direction_by_distance,
    _fix_ring_direction_by_winding,
    _prepare_prox_dist_boundary_pts,
    _ring_is_ostium,
    _rotate_to_nearest_iv,
)
from .end_cuts import cut_clean_ends, end_target
from .helpers import _fast_fix_normals, _plane_normal_svd
from .side_branches import reconnect_side_branches_report, side_branch_targets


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
    if tree is not None and centerlines is None:
        raise ValueError(
            "reconnecting side branches with a tree needs the vessel centerlines "
            '(centerlines={"rca": rca_cl, "lca": lca_cl})'
        )
    iv_mesh = iv_mesh.downsample(n_points_iv_cont)
    iv_mesh_points = [
        (p.x, p.y, p.z) for frame in iv_mesh.frames for p in frame.lumen.points
    ]
    proximal_centroid = iv_mesh.frames[0].centroid
    distal_centroid = iv_mesh.frames[-1].centroid
    proximal_points = iv_mesh.frames[0].lumen.points
    distal_points = iv_mesh.frames[-1].lumen.points

    # Vessel axis: outward for the proximal patch points toward frames[0], and
    # vice-versa for the distal patch.  Needed before the boundary prep, since
    # the ostium plane is slid along the proximal outward direction.
    prox_c = np.array(iv_mesh.frames[0].centroid)
    dist_c = np.array(iv_mesh.frames[-1].centroid)
    prox_outward = prox_c - dist_c  # points toward the proximal end
    dist_outward = dist_c - prox_c  # points toward the distal end

    target_n = max(3, round(boundary_point_ratio * len(proximal_points)))

    clean_ends: dict[str, int] = {}
    if tree is not None:
        mesh, results, clean_ends, proximal_is_ostium = cut_clean_ends(
            mesh,
            results,
            tree,
            proximal_centroid,
            distal_centroid,
            proximal_is_ostium,
            proximal_cut_slice=proximal_cut_slice,
            distal_cut_slice=distal_cut_slice,
        )

    prox_boundary_pts, dist_boundary_pts, mesh, prox_half_a_weight = (
        _prepare_prox_dist_boundary_pts(
            mesh,
            results,
            proximal_centroid,
            distal_centroid,
            proximal_is_ostium=proximal_is_ostium,
            proximal_iv_frame_pts=iv_mesh.frames[0].lumen.points,
            clamp_overshoot=clamp_overshoot,
            target_n=target_n,
            prox_outward=prox_outward,
            prox_start_mode=prox_start_mode,
            proximal_aortic_thickness=iv_mesh.frames[0].lumen.aortic_thickness,
            seam_points_a=seam_points_a,
            seam_points_b=seam_points_b,
            clean_ends=clean_ends,
        )
    )
    conditioned_prox = prox_boundary_pts
    prox_point_step = max(1, len(proximal_points) // len(prox_boundary_pts))
    dist_point_step = max(1, len(distal_points) // len(dist_boundary_pts))

    # Adjust start point
    if prox_start_mode == "highest_z" or dist_start_mode == "highest_z":
        iv_mesh = iv_mesh.sort_frame_points()
        proximal_points = iv_mesh.frames[0].lumen.points
        distal_points = iv_mesh.frames[-1].lumen.points
    if prox_start_mode == "highest_z":
        prox_boundary_pts = _adjust_start_point_by_z(prox_boundary_pts)
    else:
        prox_boundary_pts = _rotate_to_nearest_iv(prox_boundary_pts, proximal_points[0])
    if dist_start_mode == "highest_z":
        dist_boundary_pts = _adjust_start_point_by_z(dist_boundary_pts)
    else:
        dist_boundary_pts = _rotate_to_nearest_iv(dist_boundary_pts, distal_points[0])

    # Check / fix winding direction of each boundary ring vs its IV ring
    # independently, using the method that matches the start-point strategy.
    if prox_start_mode == "highest_z":
        prox_boundary_pts = _fix_ring_direction_by_winding(
            prox_boundary_pts, proximal_points
        )
    else:
        prox_boundary_pts = _fix_ring_direction_by_distance(
            prox_boundary_pts, proximal_points, prox_point_step
        )

    if dist_start_mode == "highest_z":
        dist_boundary_pts = _fix_ring_direction_by_winding(
            dist_boundary_pts, distal_points
        )
    else:
        dist_boundary_pts = _fix_ring_direction_by_distance(
            dist_boundary_pts, distal_points, dist_point_step
        )

    # Step 3: stitch each boundary ring to its IV ring.  The fillet only ever
    # rounds the ostium's Half A, so the distal seam is always a direct strip.
    prox_fillet_weight = None
    if prox_half_a_weight is not None:
        prox_fillet_weight = _carry_ring_weights(
            conditioned_prox, prox_half_a_weight, prox_boundary_pts
        )
    elif fillet_bulge > 0.0:
        print(
            "Warning: fillet_bulge only rounds the ostium's Half A, which needs "
            "prox_start_mode='highest_z' and an ostial proximal ring (one that "
            "splits into two halves); stitching without it."
        )
    prox_patch = _stitch_rings(
        prox_boundary_pts,
        proximal_points,
        prox_outward,
        fillet_bulge=fillet_bulge if prox_fillet_weight is not None else 0.0,
        fillet_layers=fillet_layers,
        fillet_weight=prox_fillet_weight,
        fillet_direction=_ostium_away_direction(iv_mesh),
    )
    dist_patch = _stitch_rings(dist_boundary_pts, distal_points, dist_outward)
    test_mesh = geometry_to_trimesh(iv_mesh)
    test_mesh.update_faces(test_mesh.unique_faces())
    test_mesh.update_faces(test_mesh.nondegenerate_faces())
    branch_patches: list[trimesh.Trimesh] = []
    if tree is not None:
        ccta_before, iv_before = mesh, test_mesh
        reconnection = reconnect_side_branches_report(
            mesh,
            test_mesh,
            list(iv_mesh.frames),
            results,
            tree,
            cast(Mapping, centerlines),
            cut_slices=branch_cut_slices,
        )
        mesh, test_mesh = reconnection.ccta_mesh, reconnection.iv_mesh
        branch_patches = reconnection.bridges
        kept = {tuple(v) for v in mesh.vertices} | {
            tuple(v) for v in test_mesh.vertices
        }
        dropped = (
            {tuple(v) for v in ccta_before.vertices}
            | {tuple(v) for v in iv_before.vertices}
        ) - kept
        if dropped:
            results.update(
                map_point_lists(
                    results, lambda pts: [p for p in pts if p not in dropped]
                )
            )
        # The holes' rim vertices moved, so take the lumen points from the mesh.
        iv_mesh_points = [tuple(v) for v in test_mesh.vertices]
    _fast_fix_normals(test_mesh)
    # Concatenating Trimeshes gives a Trimesh; trimesh only types it as Geometry.
    mesh = cast(
        trimesh.Trimesh,
        trimesh.util.concatenate(
            [mesh, prox_patch, dist_patch, test_mesh, *branch_patches]
        ),
    )
    trimesh.tol.merge = 0.001
    mesh.merge_vertices()
    if not mesh.is_watertight:
        mesh.fill_holes()
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    _fast_fix_normals(mesh)

    results["prox_boundary_points"] = prox_boundary_pts
    results["dist_boundary_points"] = dist_boundary_pts
    results["anomalous_points"] = iv_mesh_points
    results["rca_points"] = (
        iv_mesh_points + results["distal_points"] + results["proximal_points"]
    )
    results["mesh"] = mesh
    if tree is not None:
        results["cut_slices"] = {**clean_ends, **reconnection.cut_slices}
        results["not_reconnected"] = reconnection.not_reconnected

    return results


def _ostium_away_direction(iv_mesh: PyGeometry) -> np.ndarray:
    """Unit normal of the IV ostial frame, pointing away from the rest of the
    IV geometry - the side the ostial fillet bulges to, so it rounds the seam
    off toward the aorta instead of folding back into the vessel.
    """
    frame = iv_mesh.frames[0]
    pts = np.array([(p.x, p.y, p.z) for p in frame.lumen.points], dtype=np.float64)
    normal = _plane_normal_svd(pts)
    rest = np.array([f.centroid for f in iv_mesh.frames[1:]], dtype=np.float64)
    if len(rest) and np.dot(normal, np.asarray(frame.centroid) - rest.mean(axis=0)) < 0:
        normal = -normal
    return normal


def _stitch_rings(
    boundary_pts: list,
    iv_pts,
    outward_direction: np.ndarray | None = None,
    fillet_bulge: float = 0.0,
    fillet_layers: int = 2,
    fillet_weight: np.ndarray | None = None,
    fillet_direction: np.ndarray | None = None,
) -> trimesh.Trimesh:
    """Stitch an IV lumen ring to a CCTA boundary ring as a closed triangle strip.

    Walks both rings together, each step advancing whichever ring is further
    behind in normalised perimeter position and emitting one triangle for that
    advance.  This produces exactly ``len(boundary_pts) + len(iv_pts)``
    triangles - a complete annulus with no gaps - for any ratio between the two
    counts.  Equal counts give the obvious quad strip (two triangles per
    segment); unequal counts spread the extra triangles evenly around the ring
    instead of bunching them.

    Parameters
    ----------
    boundary_pts : list of tuple
        Ordered CCTA boundary vertices.
    iv_pts : list of Point
        Ordered IV lumen points (with ``.x`` / ``.y`` / ``.z``).
    outward_direction : np.ndarray, optional
        Vessel-axis direction that should point outward for this patch; the
        whole patch is flipped when its average normal disagrees.
    fillet_bulge : float, optional
        When > 0 and the two rings have equal point count, delegates to
        :func:`_stitch_rings_rounded` for a cosmetically rounded seam instead
        of the sharp direct strip.  ``0`` (default) always uses the direct
        strip below.
    fillet_layers : int, optional
        Passed through to :func:`_stitch_rings_rounded`.
    fillet_weight : np.ndarray, optional
        How much of *fillet_bulge* each strut gets, one value per boundary
        point: strut ``i`` bulges ``fillet_bulge * fillet_weight[i]`` of its
        length (``0`` = straight, ``1`` = the full bulge).
        :func:`stitch_ccta_to_intravascular` passes the ostium's Half A
        weights here - that is what confines the fillet to Half A.  ``None``
        gives every strut the full bulge.
    fillet_direction : np.ndarray, optional
        The side the arcs bulge to (see :func:`_fillet_arc_layers`).
        Defaults to *outward_direction*; with neither, the direct strip is
        used.

    Returns
    -------
    trimesh.Trimesh
        Patch mesh with the boundary vertices first, then the IV vertices.
    """
    n_b = len(boundary_pts)
    n_iv = len(iv_pts)
    if n_b < 3 or n_iv < 3:
        raise ValueError(
            f"Need at least 3 points per ring to stitch (got boundary={n_b}, iv={n_iv})."
        )

    direction = outward_direction if fillet_direction is None else fillet_direction
    weight = np.ones(n_b) if fillet_weight is None else np.asarray(fillet_weight, float)
    if fillet_bulge > 0.0 and n_b == n_iv and direction is not None and weight.any():
        return _stitch_rings_rounded(
            boundary_pts,
            iv_pts,
            outward_direction,
            bulge_fraction=fillet_bulge * weight,
            n_layers=fillet_layers,
            bulge_direction=direction,
        )

    b_arr = np.asarray(boundary_pts, dtype=np.float64)
    iv_arr = np.array([(p.x, p.y, p.z) for p in iv_pts], dtype=np.float64)
    vertices = np.vstack([b_arr, iv_arr])

    faces: list[tuple[int, int, int]] = []
    i = j = 0
    while i < n_b or j < n_iv:
        # Advance whichever ring is behind; ties go to the boundary ring.
        take_boundary = j >= n_iv or (i < n_b and (i + 1) / n_b <= (j + 1) / n_iv)
        if take_boundary:
            faces.append((i % n_b, (i + 1) % n_b, n_b + j % n_iv))
            i += 1
        else:
            faces.append((i % n_b, n_b + (j + 1) % n_iv, n_b + j % n_iv))
            j += 1

    patch = trimesh.Trimesh(
        vertices=vertices,
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )

    _orient_patch(patch, outward_direction)
    return patch


def _orient_patch(patch: trimesh.Trimesh, outward_direction: np.ndarray | None) -> None:
    """Flip *patch*'s faces in place if its average normal disagrees with
    *outward_direction* - the strip/collar is internally consistent, but may
    face inward as a whole (the proximal IV lumen winds opposite the distal
    one seen from a fixed direction).  For a roughly flat annulus the average
    normal is a reliable indicator, so it's compared against the known
    outward axis.
    """
    if outward_direction is None:
        return
    face_normals = patch.face_normals
    valid = ~np.isnan(face_normals).any(axis=1)
    if valid.any() and np.dot(face_normals[valid].mean(axis=0), outward_direction) < 0:
        patch.faces = patch.faces[:, ::-1]


def _fillet_arc_layers(
    start: np.ndarray,
    end: np.ndarray,
    bulge_direction: np.ndarray,
    bulge_fraction: np.ndarray,
    n_layers: int,
) -> np.ndarray:
    """The *n_layers* intermediate rings of a rounded seam from *start* to *end*.

    Each pair ``start[i] -> end[i]`` gets its own arc, used to round the
    direct seam between a CCTA boundary point and its IV point into a small
    fillet instead of a sharp straight strut.  The arc bulges perpendicular
    to the pair's chord, on the side *bulge_direction* points to (its part
    perpendicular to the chord, so the side follows each chord's own
    orientation), with a sine profile: zero at both endpoints, which stay
    exactly where they are, and ``bulge_fraction[i]`` times the chord length
    at the midpoint.  A chord parallel to *bulge_direction* has no such side
    and stays straight.

    Returns an ``(n_layers, len(start), 3)`` array, ordered from *start* to
    *end*.
    """
    chord = end - start
    length = np.linalg.norm(chord, axis=1)
    axis = np.divide(
        chord, length[:, None], out=np.zeros_like(chord), where=length[:, None] > 1e-9
    )
    away = np.asarray(bulge_direction, dtype=np.float64)
    away = away / np.linalg.norm(away)
    side = away - (axis @ away)[:, None] * axis
    side_len = np.linalg.norm(side, axis=1)
    side = np.divide(
        side, side_len[:, None], out=np.zeros_like(side), where=side_len[:, None] > 1e-6
    )

    t = np.arange(1, n_layers + 1) / (n_layers + 1)
    height = np.sin(np.pi * t)[:, None] * (bulge_fraction * length)[None, :]
    return start[None] + t[:, None, None] * chord[None] + height[..., None] * side[None]


def _stitch_rings_rounded(
    boundary_pts: list,
    iv_pts,
    outward_direction: np.ndarray | None,
    bulge_fraction: np.ndarray,
    n_layers: int,
    bulge_direction: np.ndarray,
) -> trimesh.Trimesh:
    """Like :func:`_stitch_rings`, but with a rounded fillet instead of a
    direct strut between each boundary point and its corresponding IV point.

    Requires ``len(boundary_pts) == len(iv_pts)`` - a 1:1 correspondence, so
    every point pair gets its own arc, bulging by its own entry of
    *bulge_fraction* to the *bulge_direction* side.  Builds *n_layers*
    intermediate rings between the boundary ring and the IV ring (see
    :func:`_fillet_arc_layers`) and triangulates each consecutive pair of
    rings as an ordinary quad strip, so the two original rings' points stay
    exactly where they were (the aortic-thickness correction is untouched)
    and only the surface between them curves.
    """
    n = len(boundary_pts)
    b_arr = np.asarray(boundary_pts, dtype=np.float64)
    iv_arr = np.array([(p.x, p.y, p.z) for p in iv_pts], dtype=np.float64)

    arcs = _fillet_arc_layers(b_arr, iv_arr, bulge_direction, bulge_fraction, n_layers)
    rings = [b_arr, *arcs, iv_arr]
    vertices = np.vstack(rings)

    faces: list[tuple[int, int, int]] = []
    for layer in range(len(rings) - 1):
        base0 = layer * n
        base1 = (layer + 1) * n
        for i in range(n):
            i2 = (i + 1) % n
            faces.append((base0 + i, base0 + i2, base1 + i))
            faces.append((base0 + i2, base1 + i2, base1 + i))

    patch = trimesh.Trimesh(
        vertices=vertices,
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    _orient_patch(patch, outward_direction)
    return patch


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
    mesh = results["mesh"]
    rings = _boundary_rings(results, mesh)
    if len(rings) < 2:
        raise ValueError(
            f"results holds {len(rings)} boundary ring(s), the stitch needs two "
            "(remove_labeled_points_from_mesh with target_boundaries=2)"
        )
    prox_ring, dist_ring, _ = _assign_rings_to_ends(
        rings, iv_mesh.frames[0].centroid, iv_mesh.frames[-1].centroid
    )
    if proximal_is_ostium is None:
        proximal_is_ostium = _ring_is_ostium(prox_ring, results)
    return {
        "distal": end_target(results, tree, "distal", dist_ring),
        "proximal": (
            None
            if proximal_is_ostium
            else end_target(results, tree, "proximal", prox_ring)
        ),
        "side_branches": side_branch_targets(mesh, results, tree),
    }
