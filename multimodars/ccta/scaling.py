from __future__ import annotations

from typing import TYPE_CHECKING

import trimesh

from ..multimodars import find_aorta_scaling as _find_aorta_scaling
from ..multimodars import find_aortic_wall_scaling as _find_aortic_wall_scaling
from ..multimodars import (
    find_distal_and_proximal_scaling as _find_distal_and_proximal_scaling,
)
from ..multimodars import (
    scale_region_centerline_morphing as _scale_region_centerline_morphing,
)
from ..multimodars import sync_results_to_mesh as _sync_results_to_mesh
from ..multimodars import sync_tree_to_mesh as _sync_tree_to_mesh

if TYPE_CHECKING:
    from ..multimodars import PyCenterline, PyDiscretizedVesselTree, PyFrame


def scale_region_centerline_morphing(
    mesh: trimesh.Trimesh,
    region_points: list,
    centerline: PyCenterline,
    radius_adjustment_mm: float,
    branch_points: dict[int, list] | None = None,
) -> trimesh.Trimesh:
    """Scale a mesh region radially around its centerline.

    Each vertex in *region_points* is displaced along the direction from the
    nearest centerline point outward (positive *radius_adjustment_mm*) or
    inward (negative).  Runs in Rust.

    Without *branch_points* the nearest point may lie on any branch, so a
    vertex near a junction can be pushed away from the wrong branch.  With
    *branch_points* (``results["rca_branches"]`` / ``results["lca_branches"]``
    from :func:`label_branches`), each labelled vertex is morphed around its
    own branch (``centerline.get_branch(branch_id)``) instead.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        The original mesh.  A copy is returned; the input is not modified.
    region_points : list of tuple
        ``(x, y, z)`` coordinates of the vertices to be scaled.  Only vertices
        present in this list are moved.
    centerline : PyCenterline
        Centerline of the vessel region used as the morphing axis.
    radius_adjustment_mm : float
        Radial change in millimetres (diameter changes by twice this).
        Positive values expand the lumen; negative values contract it.
    branch_points : dict of int to list of tuple, optional
        Branch id -> vertices, as labelled by :func:`label_branches`.  Vertices
        without a label, or labelled with a branch *centerline* does not have,
        are morphed around the whole *centerline*.

    Returns
    -------
    trimesh.Trimesh
        A new mesh with the selected region scaled.

    Raises
    ------
    ValueError
        If there are vertices to scale and *centerline* has no points.

    Warns
    -----
    If no vertices matching *region_points* are found in the mesh, a warning
    is printed and the unmodified copy is returned.

    Notes
    -----
    A negative *radius_adjustment_mm* never brings a vertex closer to its
    nearest centerline point than 10 % of its distance to it: going further
    would carry it through the centerline to the opposite side, which scaling
    back cannot undo.  The number of vertices stopped there is printed.  They
    move less than ``abs(radius_adjustment_mm)``, so scaling back by
    ``-radius_adjustment_mm`` does not return them exactly; every other vertex
    returns exactly (as long as its nearest centerline point stays the same).
    """
    return _scale_region_centerline_morphing(
        mesh, region_points, centerline, radius_adjustment_mm, branch_points
    )


def find_distal_and_proximal_scaling(
    frames: list[PyFrame],
    centerline: PyCenterline,
    results: dict,
    dist_range: int = 3,
    prox_range: int = 2,
) -> tuple[float, float]:
    """Compute the optimal radial scaling factors for the proximal and distal segments.

    Collects lumen wall points from the first *prox_range* and last *dist_range*
    imaging frames as reference geometry, then finds the scaling factors that
    best match the two ends of the anomalous segment to those references.
    Runs in Rust.

    Parameters
    ----------
    frames : list of PyFrame
        Ordered intravascular imaging frames for the vessel.
    centerline : PyCenterline
        Centerline of the vessel region.
    results : dict
        Labelled results dictionary containing ``"anomalous_points"``.
    dist_range : int, optional
        Number of frames from the distal end used as the distal reference.
        Default is ``3``.
    prox_range : int, optional
        Number of frames from the proximal end used as the proximal reference.
        Default is ``2``.

    Returns
    -------
    prox_scaling : float
        Optimal radial scaling factor for the proximal segment.
    dist_scaling : float
        Optimal radial scaling factor for the distal segment.

    Raises
    ------
    ValueError
        If *dist_range* or *prox_range* is 0, if *centerline* has no points, or
        if an end has nothing to compare: no anomalous points for it or no
        lumen points in its frames.
    """
    return _find_distal_and_proximal_scaling(
        frames, centerline, results, dist_range, prox_range
    )


def find_aorta_scaling(
    frames: list[PyFrame],
    cl_aorta: PyCenterline,
    results: dict,
    vessel: str | None = None,
) -> float:
    """Compute the optimal radial scaling factor for the aortic region.

    Extracts reconstructed wall points from the intravascular frames (using
    ``aortic_thickness`` and the ``"Wall"`` extras) as a reference, then finds
    the factor that best aligns the points removed from the coronary of the
    pullback (``"rca_removed_points"`` or ``"lca_removed_points"``) to those
    references. Runs in Rust.

    Only the half of the ``"Wall"`` contour on the side of the coronary is
    used (``point_index`` below half the number of lumen points): the lumen
    moved outwards by 1 mm, which follows the shape of the vessel.  The other
    half is the block of the aortic wall.  The wall of the last frame that has
    an ``aortic_thickness`` is taken.

    Parameters
    ----------
    frames : list of PyFrame
        Intravascular imaging frames containing ``aortic_thickness`` and
        ``extras["Wall"]`` data.
    cl_aorta : PyCenterline
        Centerline of the aortic region.
    results : dict
        Labelled results dictionary containing ``"rca_removed_points"`` or
        ``"lca_removed_points"``.
    vessel : str, optional
        Coronary of the pullback, ``"rca"`` or ``"lca"``: its removed points
        are compared.  By default the vessel that has removed points; it has
        to be given if both have.

    Returns
    -------
    float
        Optimal radial scaling factor for the aortic segment.

    Raises
    ------
    KeyError
        If *results* has neither ``"rca_removed_points"`` nor
        ``"lca_removed_points"``, or not those of *vessel*.
    ValueError
        If both hold points and no *vessel* is given, if no frame has an
        ``aortic_thickness``, if a frame that has one has no ``"Wall"`` extras
        or empty ones, if *cl_aorta* has no points, or if there is nothing to
        compare: the removed points are empty.
    """
    return _find_aorta_scaling(frames, cl_aorta, results, vessel)


def find_aortic_wall_scaling(
    frames: list[PyFrame],
    cl_aorta: PyCenterline,
    results: dict,
) -> float:
    """Compute the optimal radial scaling factor for the aortic wall region.
    This is created for anomalous coronaries, and tries to optimize the aortic wall
    to the point on the first quarter towards the aortic wall of the first round
    lumen (marking the end of the intramural course).

    End of the intramural course is defined as the first lumen with an elliptic ratio <1.3.
    Runs in Rust.

    Parameters
    ----------
    frames : list of PyFrame
        Intravascular imaging frames.
    cl_aorta : PyCenterline
        Centerline of the aortic region.
    results : dict
        Labelled results dictionary containing ``"aorta_points"``.

    Returns
    -------
    float
        Optimal radial scaling factor for the aortic wall.

    Raises
    ------
    ValueError
        If no frame has a lumen with an elliptic ratio <1.3, or if there is
        nothing to compare it with: ``"aorta_points"`` is empty or *cl_aorta*
        has no points.
    """
    return _find_aortic_wall_scaling(frames, cl_aorta, results)


def sync_results_to_mesh(
    results: dict,
    old_mesh: trimesh.Trimesh,
    new_mesh: trimesh.Trimesh,
) -> dict:
    """Update all coordinate lists in *results* after vertices have been moved.

    Use this after :func:`scale_region_centerline_morphing` to keep the stored
    point lists consistent with the new vertex positions.  The two meshes must
    have the same vertex count and ordering (only positions change, no vertices
    are added or removed).  Runs in Rust.

    Parameters
    ----------
    results : dict
        Results dict whose coordinate lists should be refreshed.
    old_mesh : trimesh.Trimesh
        The mesh whose vertex positions match the current coordinate lists.
    new_mesh : trimesh.Trimesh
        The mesh with updated vertex positions (same indices, new coordinates).

    Returns
    -------
    dict
        Updated *results* with ``"mesh"`` replaced by *new_mesh* and all
        coordinate lists remapped to the new vertex positions.  That is every
        list of points, the boundary rings included, and every list in a
        ``"..._branches"`` dictionary.  A list keeps its order.  Points that
        are not vertices of *old_mesh* are left out.

    Raises
    ------
    ValueError
        If the two meshes differ in their number of vertices.
    """
    return _sync_results_to_mesh(results, old_mesh, new_mesh)


def sync_tree_to_mesh(
    tree: PyDiscretizedVesselTree,
    old_mesh: trimesh.Trimesh,
    new_mesh: trimesh.Trimesh,
    k: int = 4,
) -> PyDiscretizedVesselTree:
    """Move the contours of a discretized tree along with the mesh they were cut from.

    The tree's contours lie on the mesh surface, but are not mesh vertices, so
    unlike :func:`sync_results_to_mesh` they cannot be looked up by position.
    Each contour point instead moves by the displacement of its *k* nearest
    vertices of *old_mesh* (weighted by inverse distance), which follows any
    region scaling - proximal, distal, aortic or the remaining vessels - without
    knowing which region a contour belongs to.  Use it after every
    :func:`scale_region_centerline_morphing`, next to
    :func:`sync_results_to_mesh`, so the stitch (which reads the tree) sees the
    scaled vessels.  Runs in Rust.

    Parameters
    ----------
    tree : PyDiscretizedVesselTree
        Tree discretized on *old_mesh* (or on a mesh synced to it).  Updated in
        place.
    old_mesh, new_mesh : trimesh.Trimesh
        The mesh before and after the vertices were moved, with the same vertex
        count and ordering.
    k : int, optional
        Number of nearest vertices each contour point follows (default 4), at
        most the number of vertices.

    Returns
    -------
    PyDiscretizedVesselTree
        *tree*, with every contour (aorta and branches) and its centroid and
        the two ostium points moved, and the reference points recomputed.  A
        centroid (the centerline point its contour was cut at) moves by what
        the points of its contour moved on average.  If no vertex moved, the
        tree is left as it is.

    Raises
    ------
    ValueError
        If the two meshes differ in their number of vertices, or *k* is 0.
    """
    return _sync_tree_to_mesh(tree, old_mesh, new_mesh, k)
