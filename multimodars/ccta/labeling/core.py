from __future__ import annotations

from pathlib import Path

import trimesh

from ...io.read_geometrical import read_mesh
from ...multimodars import PyCenterline
from ...multimodars import label_anomalous_region as _label_anomalous_region
from ...multimodars import label_branches as _label_branches
from ...multimodars import label_geometry as _label_geometry
from ..debug_plots import plot_results_key


def label_geometry(
    path_ccta_geometry: Path | str | trimesh.Trimesh,
    centerline_aorta: PyCenterline,
    centerline_rca: PyCenterline,
    centerline_lca: PyCenterline,
    acute_takeoff_rca: bool = False,
    acute_takeoff_lca: bool = False,
    range_mm_takeoff_rca: float = 60.0,
    range_mm_takeoff_lca: float = 60.0,
    step_size_mm: float = 1.0,
    bounding_sphere_radius_mm_rca: float = 3.0,
    bounding_sphere_radius_mm_lca: float = 3.0,
    tolerance_float: float = 1e-6,
    control_plot: bool = True,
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

    Parameters
    ----------
    path_ccta_geometry : Path or str
        Path to the CCTA surface mesh file (any format supported by
        :func:`multimodars.io.read_geometrical.read_mesh`).
    centerline_aorta : PyCenterline
        Aortic centerline. Used as-is - load and prepare it beforehand (branch
        extraction, trimming, resampling, orientation, smoothing), e.g. with
        :func:`~multimodars.ccta.centerline_prep.load_centerline` followed by
        :func:`~multimodars.ccta.centerline_prep.prepare_centerline`.
    centerline_rca : PyCenterline
        RCA centerline, prepared the same way as *centerline_aorta*.
    centerline_lca : PyCenterline
        LCA centerline, prepared the same way as *centerline_aorta*.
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
        mesh vertices around each centerline point of the rca.  Default is ``3.0``.
    bounding_sphere_radius_mm_lca : float, optional
        Radius in millimetres of the rolling sphere used to collect candidate
        mesh vertices around each centerline point of the lca.  Default is ``3.0``.
    tolerance_float : float, optional
        Distance tolerance used when matching mesh vertices to points during
        face lookup.  Default is ``1e-6``.
    control_plot : bool, optional
        When ``True`` opens an interactive 3-D scene showing the labelled mesh
        after processing.  Default is ``True``.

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

    Raises
    ------
    Exception
        Re-raises any error that occurs while reading the mesh or centerline
        files, after printing a descriptive message.
    """
    if isinstance(path_ccta_geometry, trimesh.Trimesh):
        mesh = path_ccta_geometry
        print(
            f"Using provided mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces"
        )
    else:
        try:
            mesh = read_mesh(path_ccta_geometry)
            print(
                f"Loaded mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces"
            )
        except Exception as e:
            print(f"Error reading CCTA mesh from {path_ccta_geometry}: {e}")
            raise

    results = _label_geometry(
        mesh,
        centerline_aorta,
        centerline_rca,
        centerline_lca,
        acute_takeoff_rca=acute_takeoff_rca,
        acute_takeoff_lca=acute_takeoff_lca,
        range_mm_takeoff_rca=range_mm_takeoff_rca,
        range_mm_takeoff_lca=range_mm_takeoff_lca,
        step_size_mm=step_size_mm,
        bounding_sphere_radius_mm_rca=bounding_sphere_radius_mm_rca,
        bounding_sphere_radius_mm_lca=bounding_sphere_radius_mm_lca,
        tolerance_float=tolerance_float,
    )

    if control_plot:
        plot_results_key(
            results,
            aorta_points=True,
            rca_points=True,
            lca_points=True,
            rca_removed_points=True,
            proximal_points=True,
            distal_points=False,
            anomalous_points=False,
            cl_rca=centerline_rca,
            cl_lca=centerline_lca,
            cl_aorta=centerline_aorta,
        )

    return results


def label_anomalous_region(
    centerline,
    frames,
    results: dict,
    branch_id: int = 0,
    debug_plot: bool = False,
) -> dict:
    """Split the pullback branch into proximal, anomalous and distal regions.

    Uses the intravascular imaging frames, aligned to branch *branch_id*, to find
    where along that branch the anomalous (intramural) segment begins and ends.
    Only the pullback path is split: branch *branch_id* and its parent branches,
    each up to the junction the path leaves it at (the path
    ``centerline.get_branch(branch_id, with_parents=True)`` follows).  Every
    other vertex of the vessel (its other branches, and parent vessels beyond
    the junction) goes to ``"off_path_points"`` and keeps its branch label.

    The vessel (RCA or LCA) is the one *centerline* belongs to, and its vertices
    per branch come from :func:`label_branches`.

    Parameters
    ----------
    centerline : PyCenterline
        Centerline of the whole coronary vessel, with all its branches, the one
        the branches were labelled with.
    frames : list of PyFrame
        Intravascular imaging frames, aligned onto branch *branch_id* (possibly
        continuing into its parent vessels).
    results : dict
        Labelled results with ``"mesh"`` and the per-branch labels
        (``"rca_branches"`` / ``"lca_branches"``).
    branch_id : int, optional
        Branch the frames are aligned to. Default ``0``, the main vessel.
    debug_plot : bool, optional
        When ``True`` opens an interactive visualisation of the three
        sub-regions.  Default is ``False``.

    Returns
    -------
    dict
        The input *results* dictionary extended with:

        * ``"proximal_points"`` - path vertices proximal to the anomalous segment.
        * ``"distal_points"`` - path vertices distal to the anomalous segment.
        * ``"anomalous_points"`` - path vertices within the anomalous segment.
        * ``"off_path_points"`` - the vessel's vertices off the pullback path.

        Island points dropped from the three path regions are moved from the
        vessel's labels to ``"aorta_points"``. ``"aorta_points"`` stays disjoint
        from ``"rca_removed_points"`` and ``"lca_removed_points"``, as returned
        by :func:`label_geometry`.

    Raises
    ------
    ValueError
        If the branches were not labelled, *branch_id* is not a labelled
        branch, or the labels hold branches *centerline* does not have.
    """
    results = _label_anomalous_region(centerline, frames, results, branch_id)

    if debug_plot:
        plot_results_key(
            results=results,
            aorta_points=False,
            rca_points=False,
            lca_points=False,
            rca_removed_points=False,
            proximal_points=True,
            distal_points=True,
            anomalous_points=True,
            cl_rca=centerline,
            cl_lca=None,
            cl_aorta=None,
        )

    return results


def label_branches(
    centerline,
    results: dict,
    vessel: str | None = None,
    bounding_sphere_radius_mm: float = 3.0,
) -> dict:
    """Split a coronary's vertices into one label per centerline branch.

    Every vertex of ``results["{vessel}_points"]`` is assigned to exactly one
    branch of *centerline*.  A rolling sphere along each branch collects its
    candidates.  A vertex several branches collect goes to the one closest to the
    main vessel in the branch tree (a parent before its children, so the parent
    keeps its wall at a junction), then to the nearest of those.  A vertex no
    sphere reaches goes to the nearest branch.

    Parameters
    ----------
    centerline : PyCenterline
        Centerline of the whole coronary, with its branches.
    results : dict
        Labelled results dictionary (e.g. from :func:`label_geometry`).
    vessel : {"rca", "lca"}, optional
        Vessel *centerline* belongs to. By default the one whose vertices lie
        nearest to it.
    bounding_sphere_radius_mm : float, optional
        Radius of the rolling sphere used to collect candidate vertices.
        Default is ``3.0``.

    Returns
    -------
    dict
        *results* with ``"{vessel}_branches"``: a dict from every branch id of
        *centerline* (``centerline.branch_ids()``, 0 being the main vessel) to
        the list of its vertices.  The lists partition
        ``results["{vessel}_points"]``.
    """
    return _label_branches(centerline, results, vessel, bounding_sphere_radius_mm)
