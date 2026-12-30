from __future__ import annotations

import numpy as np
import trimesh

from ..multimodars import fill_ring_on_vessel_wall as _fill_ring_on_vessel_wall
from ..multimodars import fix_and_remesh_stitched_mesh as _fix_and_remesh_stitched_mesh
from ..multimodars import manual_hole_fill as _manual_hole_fill
from ..multimodars import postprocess_stitched_mesh as _postprocess_stitched_mesh


def manual_hole_fill(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Fill holes by fan-triangulating each boundary loop to its centroid.

    One centroid vertex per loop, weighted by edge length, and fan faces wound
    like the faces around the loop.  Afterwards the faces are made to wind
    consistently and closed parts to face outward, as
    ``trimesh.Trimesh.fix_normals`` does.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Mesh with open boundary loops.

    Returns
    -------
    trimesh.Trimesh
        A new mesh with every loop closed.  The vertices of *mesh* come first,
        in their order, then one vertex per loop.
    """
    return _manual_hole_fill(mesh)


def fill_ring_on_vessel_wall(
    mesh: trimesh.Trimesh,
    ring: list[int],
    axis: np.ndarray,
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Close one boundary ring with a patch that follows the wall of a vessel.

    Meant for the hole a removed side branch leaves on its parent vessel: a
    flat fan would cut a chord through the parent's lumen.  The ring is shrunk
    towards its centroid in concentric layers, and every layer vertex is pushed
    radially away from the parent centerline *axis* to the wall radius,
    interpolated from the ring's own distance to the axis.  Only this ring is
    closed, and the mesh's other open boundaries are left alone.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Mesh with the open ring.
    ring : list of int
        Vertex indices of the ring in walk order.
    axis : (M, 3) array
        Centerline points of the parent vessel, in order.

    Returns
    -------
    (trimesh.Trimesh, (K, 3) array)
        The patched mesh, and the coordinates of the vertices the patch added.
        A ring of fewer than three vertices is left open: *mesh* itself comes
        back, with no added vertices.
    """
    return _fill_ring_on_vessel_wall(mesh, ring, axis)


def postprocess_stitched_mesh(
    mesh: trimesh.Trimesh,
    *,
    target_edge_length_mm: float | None = None,
    remesh_iterations: int = 10,
    lamb: float = 0.5,
    nu: float = 0.5,
    verbose: bool = False,
) -> trimesh.Trimesh:
    """Remesh and smooth a stitched mesh.

    A separate, explicit step from :func:`~multimodars.ccta.stitch` - call this
    on its result when the heavier remesh/smooth pass is wanted.  The mesh is
    remeshed as by :func:`fix_and_remesh_stitched_mesh` and then smoothed with
    ten steps of the Taubin filter (``trimesh.smoothing.filter_taubin``).

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Input stitched mesh.
    target_edge_length_mm : float, optional
        Passed to :func:`fix_and_remesh_stitched_mesh`.
    remesh_iterations : int, optional
        Passed to :func:`fix_and_remesh_stitched_mesh`.
    lamb : float, optional
        How far a vertex moves towards the mean of its neighbours in every
        first smoothing step, as a fraction of the way (default 0.5).
    nu : float, optional
        How far it moves back out in every second step (default 0.5).
    verbose : bool, optional
        Passed to :func:`fix_and_remesh_stitched_mesh`.

    Returns
    -------
    trimesh.Trimesh
        The remeshed and smoothed surface, a new mesh.

    Raises
    ------
    ValueError
        As :func:`fix_and_remesh_stitched_mesh`.
    """
    return _postprocess_stitched_mesh(
        mesh,
        target_edge_length_mm=target_edge_length_mm,
        remesh_iterations=remesh_iterations,
        lamb=lamb,
        nu=nu,
        verbose=verbose,
    )


def fix_and_remesh_stitched_mesh(
    mesh: trimesh.Trimesh,
    *,
    target_edge_length_mm: float | None = None,
    remesh_iterations: int = 10,
    verbose: bool = False,
) -> trimesh.Trimesh:
    """Fill holes and remesh a stitched mesh.

    Steps
    -----
    1. Repair non-manifold edges/vertices: at most two faces at an edge (the
       smallest of more go), one fan of faces at a vertex, no face twice and
       none without area.
    2. Close holes - flat fill (all holes of up to 1000 edges).
    3. Isotropic remesh to ``target_edge_length_mm``.  Edges where the surface
       bends by more than 30 degrees are kept.
    4. Make the faces wind consistently and face outward; if the mesh is not
       watertight then, repair and close holes once more.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Input trimesh (the stitched surface).
    target_edge_length_mm : float, optional
        Target edge length in mm for the isotropic remesh.  If ``None``,
        uses the 25th-percentile edge length of the input mesh (preserves
        the fine IV-mesh resolution as reference).
    remesh_iterations : int, optional
        Number of isotropic remeshing iterations (default 10).
    verbose : bool, optional
        Print progress info.

    Returns
    -------
    trimesh.Trimesh
        The remeshed surface, a new mesh.

    Raises
    ------
    ValueError
        If *mesh* has no faces or none with an area, if
        ``target_edge_length_mm`` is not above 0, or if ``remesh_iterations`` is
        negative.
    """
    return _fix_and_remesh_stitched_mesh(
        mesh,
        target_edge_length_mm=target_edge_length_mm,
        remesh_iterations=remesh_iterations,
        verbose=verbose,
    )
