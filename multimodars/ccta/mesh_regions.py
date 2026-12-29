"""Add/remove mesh vertex regions by label.

Cross-cutting mesh-region utilities used throughout the pipeline: trimming a
labelled region off the CCTA mesh before stitching (:func:`stitch` in
``__init__.py``), extracting a single labelled sub-region for STL export, and
building an isolated wall mesh, and removing a labelled side branch
(:func:`remove_branch`). None of this is stitching-specific, hence its
own module rather than living inside :mod:`multimodars.ccta.stitching`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import trimesh

from ..multimodars import cut_at_slice as _cut_at_slice
from ..multimodars import (
    extract_region_with_border_faces as _extract_region_with_border_faces,
)
from ..multimodars import (
    keep_labeled_points_from_mesh as _keep_labeled_points_from_mesh,
)
from ..multimodars import remove_branch as _remove_branch
from ..multimodars import (
    remove_labeled_points_from_mesh as _remove_labeled_points_from_mesh,
)

if TYPE_CHECKING:
    from ..multimodars import PyCenterline, PyDiscretizedVesselTree


def remove_labeled_points_from_mesh(
    results: dict,
    region_keys: list[str] | str = "anomalous_points",
    target_boundaries: int | None = 1,
) -> dict:
    """Remove one or more labeled regions of vertices from the mesh.

    Deletes the vertices stored under *region_keys* (and any faces referencing
    them) from the mesh and updates every vertex list in *results* to the
    trimmed mesh.  Runs in Rust.

    Parameters
    ----------
    results : dict
        Dictionary containing at minimum the key ``"mesh"``.  Every other
        vertex list (``"aorta_points"``, ``"distal_points"``, each branch in
        ``"rca_branches"``, ...) is updated to the trimmed mesh.
    region_keys : str or list of str
        Key(s) in *results* whose point lists should be removed from the mesh.
        Defaults to ``"anomalous_points"`` for backwards compatibility.
    target_boundaries : int or None
        Number of open-boundary rings the removal is expected to create.
        Removing a single blob leaves one ring (default); removing a region
        that splits the surface (e.g. aorta + intramural wall) can leave two.
        The rim is cleaned and reduced to this many rings before it is stored
        (surplus rings are joined); ``None`` keeps every ring as it is.
        Rims of branches off the pullback path (``"off_path_points"``) that
        leave the removed region are not counted: they stay as they are, with
        a warning, for the stitch to reconnect.

    Returns
    -------
    dict
        A new dict with ``"mesh"`` replaced by the trimmed mesh, all
        *region_keys* cleared, and every other vertex list updated to it, in
        vertex order.  The open boundary exposed by the removal is stored both
        per ring - ``"boundary_points_1"``, ``"boundary_points_2"``, ... in walk
        order - and flattened into ``"boundary_points"``; rings stored by an
        earlier call are replaced.  A ring starts at its lowest vertex.
        *results* itself is returned if *region_keys* hold no vertex of the
        mesh.

    Warns
    -----
    UserWarning
        If vertices off the pullback path border the removed region.
    """
    return _remove_labeled_points_from_mesh(results, region_keys, target_boundaries)


def keep_labeled_points_from_mesh(
    results: dict,
    region_key: str | list[str],
    target_boundaries: int | None = 1,
) -> dict:
    """Keep only the labeled region of vertices and remove everything else.

    Retains only the vertices stored under *region_key* (and the faces that
    reference exclusively those vertices) and updates every vertex list in
    *results* to the trimmed mesh.  Runs in Rust.

    Parameters
    ----------
    results : dict
        Dictionary containing at minimum the key ``"mesh"``.  Every other
        vertex list (``"aorta_points"``, ``"distal_points"``, each branch in
        ``"rca_branches"``, ...) is updated to the trimmed mesh.
    region_key : str or list[str]
        Key (or list of keys) in *results* whose point lists define the
        vertices to *keep*.  When multiple keys are given the union of all
        their point sets is kept.
    target_boundaries : int or None
        Number of open-boundary rings the trim is expected to leave.  The rim
        is cleaned and reduced to this many rings before it is stored;
        ``None`` keeps every ring as it is.

    Returns
    -------
    dict
        A new dict with ``"mesh"`` replaced by the trimmed mesh and every
        vertex list updated to it, in vertex order.  The open boundary is
        stored both per ring - ``"boundary_points_1"``,
        ``"boundary_points_2"``, ... in walk order - and flattened into
        ``"boundary_points"``.  *results* itself is returned if *region_key*
        holds no vertex of the mesh.
    """
    return _keep_labeled_points_from_mesh(results, region_key, target_boundaries)


def extract_region_with_border_faces(
    mesh: trimesh.Trimesh,
    region_points: list,
) -> trimesh.Trimesh:
    """Return a sub-mesh containing every face that touches at least one vertex
    in *region_points*.

    Unlike :func:`keep_labeled_points_from_mesh`, which only keeps faces whose
    *all* vertices belong to the region, this function uses an
    **at-least-one-vertex** criterion.  The result therefore includes the thin
    ring of adjacent-region vertices that share a face with the target region,
    giving seamless overlapping boundaries when meshes of different labels are
    exported side-by-side.
    """
    return _extract_region_with_border_faces(mesh, region_points)


def remove_branch(
    results: dict,
    centerline: PyCenterline,
    branch_id: int,
    fill_hole: bool = True,
) -> tuple[dict, PyCenterline]:
    """Cut a side branch off the mesh and the centerline, and close its ostium.

    The branch's vertices are its label from :func:`~multimodars.label_branches`
    (``results["rca_branches"][branch_id]`` or the LCA's, whichever vessel
    *centerline* belongs to).  Every branch growing out of *branch_id* is
    removed with it, and so are vertices that only hung on to the mesh
    through the branch.  Runs in Rust.

    Branch ids are not renumbered: the removed branches are dropped from the
    vessel's branch labels and from the returned centerline, the other branches
    keep their id.

    Parameters
    ----------
    results : dict
        Labelled results with ``"mesh"`` and the per-branch labels.
    centerline : PyCenterline
        Whole centerline of the vessel the branch belongs to.
    branch_id : int
        Side branch to remove (not 0, the main vessel).
    fill_hole : bool, optional
        Close the ostium with a patch following the parent vessel's wall
        (default).  With ``False`` the hole stays open and its rim is stored
        as ``"boundary_points_1"`` / ``"boundary_points"``.  A branch that
        also touches the mesh elsewhere leaves a second opening there
        (``"boundary_points_2"``), which is closed on its own, on the wall of
        the nearest remaining branch of the vessel, with a printed warning.

    Returns
    -------
    (dict, PyCenterline)
        A new dict (mesh without the branch, every vertex list updated to it,
        patch vertices added to the labels most of the ostium rim carries) and
        the centerline without the removed branches.

    Raises
    ------
    ValueError
        If *branch_id* is 0 or not in *centerline*, or the branches were not
        labelled.
    """
    return _remove_branch(results, centerline, branch_id, fill_hole)


def cut_at_slice(
    results: dict,
    tree: PyDiscretizedVesselTree,
    centerline: PyCenterline,
    vessel: str,
    slice_idx: int,
    branch_id: int = 0,
    keep: str = "larger",
    search_radius_factor: float = 2.0,
    snap_fraction: float = 0.2,
) -> tuple[dict, PyCenterline, trimesh.Trimesh]:
    """Cut the mesh and its centerline at a slice of the discretized tree, capping the cut.

    Only the slice's plane is taken from *tree* (through the contour's
    centroid, normal to it), so ``results["mesh"]`` may have been scaled,
    smoothed or remeshed since :func:`~multimodars.discretize_vessel_tree`.
    Only the vessel ring around the slice centre is cut, every other part of
    the mesh crossing the plane is left alone. Ring vertices lie exactly on
    the plane, and the ring is closed with a flat fan around its centroid, so
    the end is a clean planar inlet/outlet. Branches leaving the dropped part
    are dropped with it.

    The centerline is cut at the slice centre on the same side, so its new end
    point lies exactly on the cap. Branches removed with the dropped part are
    removed from the centerline and the branch labels too, the others keep
    their id. *tree* is not changed: its slices beyond the cut are stale.

    Parameters
    ----------
    results : dict
        Results with ``"mesh"`` and its vertex labels.
    tree : PyDiscretizedVesselTree
        Discretized tree giving the plane.
    centerline : PyCenterline
        Whole centerline of *vessel*, the one *tree* was discretized with.
    vessel : {"aorta", "rca", "lca"}
        Vessel to cut: ``tree.discretized_aorta`` or the branch
        ``tree.<vessel>[branch_id]``.
    slice_idx : int
        Index into that vessel's ``contours`` list (negative counts from the
        distal end). Not the contour ``id``: end slices may have been trimmed.
    branch_id : int, optional
        Branch of *vessel* (ignored for the aorta). Default 0, the main vessel.
    keep : {"larger", "proximal", "distal"}, optional
        Side of the plane that stays: the one with the larger surface area
        (default, independent of the centerline direction), or the side
        against / along the centerline direction.
    search_radius_factor : float, optional
        Only the mesh within this multiple of the slice radius from its
        centre is cut. Raise it if the vessel has widened since discretizing.
    snap_fraction : float, optional
        Vertices closer to the plane than this fraction of a crossed edge are
        moved onto it instead of splitting the edge, avoiding sliver
        triangles. ``0`` splits every crossed edge.

    Returns
    -------
    (dict, PyCenterline, trimesh.Trimesh)
        A new dict with the cut and capped ``"mesh"`` and every vertex list
        updated to it (removed vertices dropped, snapped ones moved, the new
        ring and cap vertices added to the labels the ring's neighbours carry),
        the cut centerline, and a copy of the cap as its own mesh for export: its vertices are the
        ring in order, then the centre, with the faces' normals pointing out
        of the kept mesh.

    Raises
    ------
    ValueError
        If no closed ring of the mesh encloses the slice centre (the plane
        cuts a junction, choose a slice further from it), the ring does not
        separate the mesh, or the ring is not star-shaped around its centroid.
        If the slice centre is further from *centerline* than the slice
        radius, or the kept part would be cut off from the rest of the
        centerline.
    IndexError
        If *slice_idx* is beyond the slices of the vessel.
    """
    return _cut_at_slice(
        results,
        tree,
        centerline,
        vessel,
        slice_idx,
        branch_id,
        keep,
        search_radius_factor,
        snap_fraction,
    )
