from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import trimesh

from ..io.write_geometries import export_section_stl as export_section_stl
from ..multimodars import create_wall_mesh as _create_wall_mesh
from ..multimodars import label as _label
from ..multimodars import scale as _scale
from ..multimodars import stitch as _stitch
from . import centerline_prep as centerline_prep
from . import debug_plots as debug_plots
from . import labeling as labeling
from . import mesh_regions as mesh_regions
from . import scaling as scaling
from . import stitching as stitching

if TYPE_CHECKING:
    from ..multimodars import (
        PyCenterline,
        PyDiscretizedVesselTree,
        PyFrame,
        PyGeometry,
    )


# -------------------------------
# Convenience Functions
# -------------------------------
def label(
    path_ccta_geometry: Path | str | trimesh.Trimesh,
    path_centerline_aorta: Path | str | PyCenterline | np.ndarray,
    path_centerline_rca: Path | str | PyCenterline | np.ndarray,
    path_centerline_lca: Path | str | PyCenterline | np.ndarray,
    aligned_frames: list[PyFrame],
    acute_takeoff_rca: bool = False,
    acute_takeoff_lca: bool = False,
    range_mm_takeoff_rca: float = 60.0,
    range_mm_takeoff_lca: float = 60.0,
    step_size_mm: float = 1.0,
    bounding_sphere_radius_mm_rca: float = 3.0,
    bounding_sphere_radius_mm_lca: float = 3.0,
    tolerance_float: float = 1e-6,
    control_plot: bool = True,
    branch_id: int = 0,
    bounding_sphere_radius_mm_branches: float = 3.0,
) -> dict:
    """Label CCTA mesh vertices as aorta, RCA, or LCA using centerline-based region detection.

    Loads a 3-D surface mesh and three centerlines (aorta, RCA, LCA), then assigns
    each mesh vertex to one of the anatomical regions. For vessels with an acute
    takeoff angle from the aorta (e.g. an anomalous intramural course, or simply
    an acute ostium where the coronary and aortic walls overlap) an additional
    occlusion-removal step uses ray-triangle intersection to strip the overlapping
    points, followed by adjacency-map reclassification to clean up isolated
    mis-labelled vertices. Herfore, a ray is cast from every aorta point to the
    centerline points of the coronary near the ostium and if 3 faces are
    intersected by the ray the points from the first face must correspond to the
    overlapping/intramural section.

    The coronary vertices are then split per centerline branch
    (:func:`~multimodars.label_branches`), and for the vessel with the acute
    takeoff the pullback branch *branch_id* is split into proximal, anomalous and
    distal sub-regions (:func:`~multimodars.label_anomalous_region`): the
    intravascular imaging frames determine where along that branch the anomalous
    (intramural) segment begins and ends.

    Parameters
    ----------
    path_ccta_geometry : Path, str or trimesh.Trimesh
        Path to the CCTA surface mesh, an STL file read with
        :func:`multimodars.io.read_geometrical.read_mesh`, or the mesh itself.
    path_centerline_aorta : PyCenterline, Path, str, or numpy.ndarray
        Aortic centerline: a ``.vtp`` file path, a CSV file path (comma-delimited,
        columns: x, y, z, …), an existing ``PyCenterline``, or an array of points.
        Loaded and oriented (``orient_by_max_z``) automatically; if it needs
        trimming, resampling, or branch extraction first, prepare it beforehand
        with :func:`multimodars.prepare_centerline` and pass the resulting
        ``PyCenterline`` directly.
    path_centerline_rca : PyCenterline, Path, str, or numpy.ndarray
        RCA centerline, same accepted formats as *path_centerline_aorta*.
    path_centerline_lca : PyCenterline, Path, str, or numpy.ndarray
        LCA centerline, same accepted formats as *path_centerline_aorta*.
    aligned_frames : list of PyFrame
        Ordered list of intravascular imaging frames for the vessel.
    acute_takeoff_rca : bool, optional
        When ``True`` applies ray-triangle occlusion removal to the RCA region
        to strip points overlapping the aortic wall near an acute-angle takeoff
        (e.g. anomalous/intramural courses).  Default is ``False``.
    acute_takeoff_lca : bool, optional
        When ``True`` applies ray-triangle occlusion removal to the LCA region,
        same as *acute_takeoff_rca* but for the LCA.  Default is ``False``.
    range_mm_takeoff_rca : float, optional
        Arc-length in mm along the RCA centerline, from its proximal end,
        examined during occlusion removal (the overlapping/intramural segment
        length). Expressed as a physical length rather than a point count so
        it stays correct regardless of centerline resampling density.
        Default is ``60.0``.
    range_mm_takeoff_lca : float, optional
        Same as *range_mm_takeoff_rca* but for the LCA. Default is ``60.0``.
    step_size_mm : float, optional
        Step size in mm for iterating over coronary centerline points during
        occlusion removal.  Default is ``1.0`` mm.
    bounding_sphere_radius_mm_rca : float, optional
        Radius in millimetres of the rolling sphere used to collect candidate
        mesh vertices around each centerline point of the RCA.  Default is
        ``3.0``.
    bounding_sphere_radius_mm_lca : float, optional
        Radius in millimetres of the rolling sphere used to collect candidate
        mesh vertices around each centerline point of the LCA.  Default is
        ``3.0``.
    tolerance_float : float, optional
        Distance tolerance used when matching mesh vertices to points during
        face lookup.  Default is ``1e-6``.
    control_plot : bool, optional
        When ``True`` opens an interactive 3-D scene showing the labelled mesh
        after all labelling steps, with the oriented centerlines.  Default is
        ``True``.
    branch_id : int, optional
        Branch of the acute-takeoff vessel the frames are aligned to. Default
        ``0``, the main vessel.
    bounding_sphere_radius_mm_branches : float, optional
        Radius in millimetres of the sphere used to split the coronary
        vertices per centerline branch (*bounding_sphere_radius_mm* of
        :func:`~multimodars.label_branches`).  Default is ``3.0``.

    Returns
    -------
    results : dict
        Dictionary with keys:

        * ``"mesh"`` - the original :class:`trimesh.Trimesh` object.
        * ``"aorta_points"`` - list of ``(x, y, z)`` tuples for aortic vertices.
        * ``"rca_points"`` - list of ``(x, y, z)`` tuples for RCA vertices.
        * ``"lca_points"`` - list of ``(x, y, z)`` tuples for LCA vertices.
        * ``"rca_removed_points"`` - RCA vertices removed by occlusion detection.
        * ``"lca_removed_points"`` - LCA vertices removed by occlusion detection.
        * ``"rca_branches"`` / ``"lca_branches"`` - vertices per branch id.
        * ``"proximal_points"``, ``"anomalous_points"``, ``"distal_points"``,
          ``"off_path_points"`` - with an acute takeoff, see
          :func:`~multimodars.label_anomalous_region`.

    Raises
    ------
    FileNotFoundError
        If the mesh file or a centerline file does not exist.
    ValueError
        If the mesh or a centerline cannot be read, or a labelling step fails
        (with an acute takeoff, for example, when *aligned_frames* is empty).
    """
    results, ao_cl, rca_cl, lca_cl = _label(
        path_ccta_geometry,
        path_centerline_aorta,
        path_centerline_rca,
        path_centerline_lca,
        aligned_frames,
        acute_takeoff_rca,
        acute_takeoff_lca,
        range_mm_takeoff_rca,
        range_mm_takeoff_lca,
        step_size_mm,
        bounding_sphere_radius_mm_rca,
        bounding_sphere_radius_mm_lca,
        tolerance_float,
        branch_id,
        bounding_sphere_radius_mm_branches,
    )

    if control_plot:
        debug_plots.plot_results_key(
            results,
            aorta_points=True,
            rca_points=True,
            lca_points=True,
            rca_removed_points=True,
            proximal_points=True,
            distal_points=False,
            anomalous_points=False,
            cl_rca=rca_cl,
            cl_lca=lca_cl,
            cl_aorta=ao_cl,
        )

    return results


def scale(
    results: dict,
    cl_vessel: PyCenterline,
    cl_aorta: PyCenterline,
    aligned_frames: list[PyFrame],
    vessel: str | None = None,
) -> dict:
    """Scale the distal, proximal, and aortic regions of the vessel mesh.

    1. Computes proximal and distal radial scaling factors via
       :func:`scaling.find_distal_and_proximal_scaling`, which matches
       the anomalous segment endpoints to lumen wall points from the first and
       last intravascular frames.
    2. Computes an aortic radial scaling factor via
       :func:`scaling.find_aorta_scaling`, which aligns the points removed
       from the coronary of the pullback (``rca_removed_points`` or
       ``lca_removed_points``) to reconstructed aortic wall points from the
       frames.
    3. Applies the scaling in sequence — distal, then aortic (``aorta_points``
       + ``rca_removed_points`` + ``lca_removed_points``), then proximal — using
       :func:`scaling.scale_region_centerline_morphing`, which displaces
       each vertex radially around its labelled branch of the centerline
       (``"rca_branches"`` / ``"lca_branches"``, when present).
    4. All coordinate lists in *results* are remapped to the scaled vertex
       positions, as :func:`scaling.sync_results_to_mesh` does.

    Only the pullback branch is scaled: branches off the pullback path
    (``"off_path_points"``) keep their size.  To scale them too, call
    :func:`scaling.scale_region_centerline_morphing` on
    ``results["off_path_points"]`` (or one branch of ``results["rca_branches"]``)
    and :func:`scaling.sync_results_to_mesh` afterwards.

    Parameters
    ----------
    results : dict
        Labelled results dictionary containing at minimum:

        * ``"mesh"`` - the :class:`trimesh.Trimesh` to scale.
        * ``"anomalous_points"`` - points in the anomalous segment.
        * ``"distal_points"`` - vertices of the distal region.
        * ``"proximal_points"`` - vertices of the proximal region.
        * ``"aorta_points"`` - vertices of the aortic wall region.
        * ``"rca_removed_points"`` or ``"lca_removed_points"`` - vertices
          removed from the coronary of the pullback by occlusion detection.

    cl_vessel : PyCenterline
        Centerline of the vessel (used for proximal/distal scaling).
    cl_aorta : PyCenterline
        Centerline of the aorta (used for aortic scaling).
    aligned_frames : list of PyFrame
        Ordered intravascular imaging frames, used as the reference geometry
        for computing all three scaling factors.
    vessel : str, optional
        Coronary of the pullback, ``"rca"`` or ``"lca"``.  By default it is
        found from the labels: the vessel points were removed from, and the
        vessel *cl_vessel* runs in for the branch labels.  It has to be given
        when points were removed from both coronaries.

    Returns
    -------
    dict
        Updated *results* with ``"mesh"`` replaced by the fully scaled mesh
        and all coordinate lists remapped to the new vertex positions. The
        dictionary passed in is left as it was.

    Raises
    ------
    KeyError
        If *results* lacks ``"mesh"`` or one of the labels listed above.
    ValueError
        If a scaling factor cannot be found from *aligned_frames*, or if both
        ``"rca_removed_points"`` and ``"lca_removed_points"`` hold points and
        no *vessel* is given.
    """
    return _scale(results, cl_vessel, cl_aorta, aligned_frames, vessel)


def stitch(
    results: dict,
    geometry: PyGeometry,
    region_remove: list[str] | str | None = None,
    prox_start_mode: str = "highest_z",
    dist_start_mode: str = "nearest_iv",
    tree: PyDiscretizedVesselTree | None = None,
    centerlines: dict[str, PyCenterline] | None = None,
    branch_cut_slices: dict[tuple[str, int], int] | None = None,
    proximal_cut_slice: int | None = None,
    distal_cut_slice: int | None = None,
) -> dict:
    """Stitch a CCTA mesh to the intravascular geometry.

    Removes labeled anatomical regions from the CCTA mesh, then stitches the
    remaining surface to the intravascular geometry reconstructed from
    *geometry*.

    *Anomalous vessel*: The recommended approach for anomalies is to remove anomalous points
    and proximal points and stitch the intravascular vessel directly to aorta with highest_z
    approach (default).

    Only the pullback branch is cut: the regions come from
    :func:`~multimodars.label_anomalous_region`, which leaves every branch off
    the pullback path in ``"off_path_points"``.  A branch leaving the removed
    segment is cut off from the vessel. Pass *tree* to join it to the
    intravascular wall, otherwise it stays loose and a warning says so.

    The result is only hole-filled, not remeshed or smoothed.  For that, run
    :func:`postprocessing.postprocess_stitched_mesh` on the returned mesh as a
    separate, explicit step.

    Parameters
    ----------
    results : dict
        Labelled results dictionary (output of :func:`scale`), containing at
        minimum ``"mesh"`` and the point-label lists produced by
        :func:`label`.
    geometry : PyGeometry
        Intravascular imaging geometry whose contours define the vessel lumen
        used as the stitching target.
    region_remove : str or list of str, optional
        Labeled regions cut out of the CCTA mesh before stitching (default
        ``["anomalous_points", "proximal_points"]``).
    prox_start_mode : str, optional
        How to choose index 0 of the proximal boundary ring before stitching.
        ``"highest_z"`` (default here) rotates to the point with the largest
        z-coordinate and treats the ostium as two halves (see
        :func:`~multimodars.ccta.stitching.stitch_ccta_to_intravascular`);
        ``"nearest_iv"`` rotates to the point closest to IV point 0.
    dist_start_mode : str, optional
        Same as *prox_start_mode* but for the distal boundary ring (default
        ``"nearest_iv"``).
    tree : PyDiscretizedVesselTree, optional
        Discretized tree of the mesh before the removal (from
        :func:`~multimodars.discretize_vessel_tree`), used to reconnect side
        branches leaving the removed segment (see
        :func:`~multimodars.ccta.stitching.reconnect_side_branches`).
    centerlines : dict of str to PyCenterline, optional
        Whole centerline of each vessel (``"rca"`` / ``"lca"``), the one
        *tree* was discretized with; needed with *tree*.
    branch_cut_slices : dict of (str, int) to int, optional
        Contour each reconnected side branch is cut at, by
        ``(vessel, branch_id)``; the first that joins a branch not listed (see
        *cut_slices* of
        :func:`~multimodars.ccta.stitching.reconnect_side_branches`).
    proximal_cut_slice, distal_cut_slice : int, optional
        With *tree*, the contour the distal rim (and a proximal rim that is not
        the ostium) is cut flat at; ``None`` (default) takes the one nearest
        the opening (see
        :func:`~multimodars.ccta.stitching.stitch_ccta_to_intravascular`).

    Returns
    -------
    dict
        Stitched results dictionary with the same structure as *results*, where
        ``"mesh"`` is the stitched, hole-filled surface.
    """
    return _stitch(
        results,
        geometry,
        region_remove,
        prox_start_mode,
        dist_start_mode,
        tree,
        centerlines,
        branch_cut_slices,
        proximal_cut_slice,
        distal_cut_slice,
    )


def create_wall_mesh(
    frames: list[PyFrame] | None,
    cl_aorta: PyCenterline,
    cl_rca: PyCenterline,
    cl_lca: PyCenterline,
    results: dict,
    aortic_scaling: float | None = None,
    coronary_scaling: float = 1.0,
) -> dict:
    """Create a wall, by assigning a wall thickness for coronaries, and then finding either
    directly the best scaling for aorta (for coronary artery anomalies), by finding the distance
    between aortic wall and the reference point on the coronary or by directly providing a scaling factor
    for coronarie sand aorta.

    The wall is built from three parts of the labelled mesh, each scaled
    radially around its own centerline and then put together into one mesh:
    the aorta (``"aorta_points"``, ``"rca_removed_points"`` and
    ``"lca_removed_points"``, with the ostia closed) and the two coronaries
    (``"rca_points"``, ``"lca_points"``).

    Parameters
    ----------
    frames : list of PyFrame or None
        Aligned intravascular frames. When given, the aortic scaling is found
        from them with :func:`scaling.find_aortic_wall_scaling` and
        *aortic_scaling* is not used.
    cl_aorta, cl_rca, cl_lca : PyCenterline
        Centerline each part is scaled around.
    results : dict
        Labelled results dictionary (output of :func:`label`).
    aortic_scaling : float, optional
        Radial adjustment of the aorta in mm, used when *frames* is ``None``.
    coronary_scaling : float, optional
        Radial adjustment of both coronaries in mm, the wall thickness.
        Default is ``1.0``.

    Returns
    -------
    dict
        *results* itself, with ``"mesh"`` replaced by the wall mesh. The point
        lists are not changed, so they still describe the mesh before.

    Raises
    ------
    ValueError
        If neither *frames* nor *aortic_scaling* is given, or the aortic
        scaling cannot be found from *frames*.
    KeyError
        If *results* lacks ``"mesh"`` or a label a part is built from.
    """
    return _create_wall_mesh(
        frames, cl_aorta, cl_rca, cl_lca, results, aortic_scaling, coronary_scaling
    )
