from __future__ import annotations

import numpy as np
import trimesh

from .multimodars import (
    PyCenterline,
    PyContourType,
    PyGeometry,
    PyInputData,
)
from .multimodars import array_to_pyinputdata as _array_to_pyinputdata
from .multimodars import geometry_to_frames_array as _geometry_to_frames_array
from .multimodars import geometry_to_trimesh as _geometry_to_trimesh
from .multimodars import numpy_to_centerline as _numpy_to_centerline
from .multimodars import numpy_to_geometry as _numpy_to_geometry
from .multimodars import numpy_to_inputdata as _numpy_to_inputdata
from .multimodars import structure_to_trimesh as _structure_to_trimesh
from .multimodars import to_array as _to_array


def to_array(generic) -> np.ndarray | dict | tuple[dict, dict]:
    """
    Convert various multimodars Py* objects into numpy array(s) or dictionaries of arrays.

    Parameters
    ----------
    generic : PyContour, PyCenterline, PyGeometry, PyGeometryPair, PyFrame, or PyInputData
        The object to be converted to numpy representation.

    Returns
    -------
    np.ndarray
        For PyContour or PyCenterline:
        A 2D array of shape (N, 4), where each row is (frame_index, x, y, z).

    dict[str, np.ndarray]
        For PyGeometry:
        A dictionary with keys for each contour type and "reference",
        each containing a 2D array of shape (M, 4), where M is the number of points in that layer.
        Key ``"structures"`` holds a ``dict[str, np.ndarray]`` mapping each
        structure kind to rows ``(frame_index, x, y, z, contour, closed)``,
        frame_index as in the other layers and ``contour`` the index of the
        structure within its frame. PyFrame and PyInputData carry the same key.

        ``frame_index`` is the number the points of a frame carry. In a
        geometry built by this package that is the frame's ``id``, its place
        in the pullback, and not the image frame, which stays on
        ``contour.original_frame`` and on the reference point. The
        ``"reference"`` row of a frame is numbered like its lumen rows, so
        :func:`numpy_to_geometry` builds the same frames again from the arrays.

    tuple[dict[str, np.ndarray], dict[str, np.ndarray]]
        For PyGeometryPair:
        A tuple of two dictionaries (one for geom_a, one for geom_b), each in the same format
        as returned for a single PyGeometry.

    dict[str, np.ndarray | list[str] | bool]
        For PyInputData:
        A dictionary containing arrays for each contour type and metadata.

    Raises
    ------
    TypeError
        If the input type is not one of the supported multimodars types.
    """
    return _to_array(generic)


def numpy_to_inputdata(
    lumen_arr: np.ndarray,
    reference_points: np.ndarray,
    diastole: bool,
    record: np.ndarray | None = None,
    eem_arr: np.ndarray | None = None,
    label: str = "",
    structures: dict[str, np.ndarray] | None = None,
    master_reference: int | None = None,
) -> PyInputData:
    """
    Build a ``PyInputData`` from numpy arrays, grouping by frame index into frames.

    Each row in the array arguments must be ``[frame_index, x, y, z]``.

    Parameters
    ----------
    lumen_arr : np.ndarray
        ``(N, 4)`` array of lumen points ``[frame_index, x, y, z]``.
    record : np.ndarray, optional
        ``(M, 4)`` array of records ``[frame, phase, measurement_1, measurement_2]``.
    reference_points : np.ndarray
        ``(N, 4)`` or ``(N, 5)`` array of rows ``[frame_index, x, y, z(, auto)]``,
        at most one per frame, frame_index numbered as in ``lumen_arr``. A
        ``(4,)`` array is one reference. The ``auto`` column is ignored.
    diastole : bool
        ``True`` if the data corresponds to the diastolic phase.
    eem_arr : np.ndarray, optional
        ``(N, 4)`` array of EEM points ``[frame_index, x, y, z]``.  Default is ``None``.
    label : str, optional
        Label string for the input data.  Default is ``""``.
    structures : dict of str to np.ndarray, optional
        Drawn contours of in-wall structures and side branches, keyed by kind
        (``"calcification"``, ``"lipid"``, ``"macrophage"``, ``"sidebranch"``
        or a custom name such as ``"fibrous_cap"``). Each value is an array of
        rows ``[frame_index, x, y, z]`` or ``[frame_index, x, y, z, contour,
        closed]`` with frame_index numbered as in ``lumen_arr``. Rows with the
        same ``(frame_index, contour)`` form one contour in row order,
        ``contour`` defaults to 0 and ``closed`` (1 or 0) to 1. In-wall
        contours must be closed, a side branch leaving the lumen is an open arc
        with both ends on the lumen border. Building the geometry turns each
        contour into a point cloud on its frame (closed contours jittered, open
        arcs turned around their axis), contours whose frame has no lumen are
        dropped with a warning.  Default is ``None``.
    master_reference : int, optional
        Frame index of the reference that aligns this geometry to other
        geometries and to the CCTA centerline. Default ``None`` uses the most
        proximal reference.

    Returns
    -------
    input_data : PyInputData
        Input data object with contours grouped by frame index.

    Raises
    ------
    ValueError
        If ``lumen_arr`` is empty.
    """
    return _numpy_to_inputdata(
        lumen_arr,
        reference_points,
        diastole,
        record,
        eem_arr,
        label,
        structures,
        master_reference,
    )


def numpy_to_geometry(
    lumen_arr: np.ndarray,
    eem_arr: np.ndarray | None = None,
    catheter_arr: np.ndarray | None = None,
    wall_arr: np.ndarray | None = None,
    reference_arr: np.ndarray | None = None,
    label: str = "",
    structures: dict[str, np.ndarray] | None = None,
    master_reference: int | None = None,
) -> PyGeometry:
    """
    Build a ``PyGeometry`` from numpy arrays, grouping by frame index into frames.

    Each row in the array arguments must be ``[frame_index, x, y, z]``.

    Parameters
    ----------
    lumen_arr : np.ndarray
        ``(N, 4)`` array of lumen points ``[frame_index, x, y, z]``.
    eem_arr : np.ndarray, optional
        ``(M, 4)`` array of EEM points ``[frame_index, x, y, z]``.  Default is ``None``.
    catheter_arr : np.ndarray, optional
        ``(K, 4)`` array of catheter points ``[frame_index, x, y, z]``.  Default is ``None``.
    wall_arr : np.ndarray, optional
        ``(L, 4)`` array of wall points ``[frame_index, x, y, z]``.  Default is ``None``.
    reference_arr : np.ndarray, optional
        ``(N, 4)`` or ``(N, 5)`` array of rows ``[frame_index, x, y, z(, auto)]``,
        at most one per frame. Each goes to the frame whose lumen rows have the
        same frame_index, others are dropped with a warning. A ``(4,)`` array is
        one reference.  Default is ``None``.
    label : str, optional
        Label string for the geometry.  Default is ``""``.
    structures : dict of str to np.ndarray, optional
        Point clouds keyed by kind, rows ``[frame_index, x, y, z]`` or
        ``[frame_index, x, y, z, contour, closed]`` as returned by
        ``to_array(geometry)["structures"]``. Each goes to the frame whose
        lumen rows have the same frame_index as is, no cloud is generated.
        Others are dropped with a warning.  Default is ``None``.
    master_reference : int, optional
        Frame index of the master reference, numbered as the rows of
        ``reference_arr``. Default ``None`` uses the most proximal (first)
        reference.

    Returns
    -------
    geometry : PyGeometry
        Geometry object with frames constructed from the provided arrays.
        The frames are in the order of their frame_index, which is also their
        ``original_frame``.

    Raises
    ------
    ValueError
        If ``lumen_arr`` is empty.
    """
    return _numpy_to_geometry(
        lumen_arr,
        eem_arr,
        catheter_arr,
        wall_arr,
        reference_arr,
        label,
        structures,
        master_reference,
    )


def numpy_to_centerline(
    arr: np.ndarray,
    aortic: bool = False,
) -> PyCenterline:
    """
    Build a ``PyCenterline`` from a numpy array.

    Linearly interpolates NaN values along each coordinate axis.  Raises
    ``ValueError`` if an entire coordinate column is NaN or fewer than two
    points remain after processing.

    Parameters
    ----------
    arr : np.ndarray
        ``(N, 3)`` array where each row is ``(x, y, z)``.
    aortic : bool, optional
        Whether to mark each point as aortic.  Default is ``False``.

    Returns
    -------
    centerline : PyCenterline
        Centerline object built from the provided points.

    Raises
    ------
    ValueError
        If ``arr`` is not ``(N, 3)``, is empty, all values in a coordinate
        column are NaN, or fewer than two points remain after interpolation.
    """
    return _numpy_to_centerline(arr, aortic)


def array_to_pyinputdata(
    lumen=None,
    eem=None,
    records=None,
    reference=None,
    diastole: bool = True,
    label: str = "",
    structures: dict[str, np.ndarray] | None = None,
) -> PyInputData:
    """
    Create a ``PyInputData`` from either ``Py*`` objects or NumPy arrays.

    Accepts existing ``PyContour`` / ``PyRecord`` instances or raw arrays.
    For layer arrays each row must be ``(frame_index, x, y, z)``.  Records
    accept a structured array or a list/array of rows
    ``(frame, phase, measurement_1, measurement_2)``.

    Parameters
    ----------
    lumen : list of PyContour or np.ndarray, optional
        Lumen contours or ``(N, 4)`` array.  Default is ``None``.
    eem : list of PyContour or np.ndarray, optional
        EEM contours or ``(N, 4)`` array.  Default is ``None``.
    records : list of PyRecord or np.ndarray, optional
        Records or ``(M, 4)`` array of ``(frame, phase, m1, m2)`` rows.
        Default is ``None``.
    reference : np.ndarray, optional
        ``(N, 4)`` or ``(N, 5)`` array of rows ``[frame_index, x, y, z(, auto)]``,
        at most one per frame. A ``(4,)`` array is one reference.
        Default is ``None``.
    diastole : bool, optional
        ``True`` if the data corresponds to the diastolic phase.
        Default is ``True``.
    label : str, optional
        Label string for the input data.  Default is ``""``.
    structures : dict of str to np.ndarray, optional
        Drawn structure contours keyed by kind, rows ``[frame_index, x, y, z]``
        or ``[frame_index, x, y, z, contour, closed]``, see
        :func:`numpy_to_inputdata`.  Default is ``None``.

    Returns
    -------
    input_data : PyInputData
        Input data object populated from the provided arguments.

    Raises
    ------
    ValueError
        If a layer array has an incompatible shape or unsupported format.
    """
    return _array_to_pyinputdata(
        lumen, eem, records, reference, diastole, label, structures
    )


def geometry_to_frames_array(geometry: PyGeometry) -> dict[str, dict[str, np.ndarray]]:
    """
    Convert a ``PyGeometry`` to a nested dictionary of numpy arrays by frame.

    Parameters
    ----------
    geometry : PyGeometry
        Geometry object to convert.

    Returns
    -------
    result : dict of str to dict of str to np.ndarray
        Mapping from frame ID strings to dictionaries of contour-type arrays.
        Each inner dictionary has keys such as ``"lumen"``, ``"eem"``,
        ``"catheter"``, ``"wall"``, and ``"reference"``, each containing a
        ``(N, 4)`` array ``[frame_index, x, y, z]``.
    """
    return _geometry_to_frames_array(geometry)


def geometry_to_trimesh(
    geometry: PyGeometry,
    contour_type: PyContourType | None = None,
) -> trimesh.Trimesh:
    """Build a trimesh surface from one contour type across all frames.

    Parameters
    ----------
    geometry:
        The geometry whose frames supply the contours.
    contour_type:
        Which contour type to use.  Defaults to ``PyContourType.Lumen``.

    Returns
    -------
    trimesh.Trimesh
        Closed tube mesh with one quad-strip per adjacent contour pair.
        Each quad is split into two triangles.

    Raises
    ------
    ValueError
        If fewer than two frames have a contour of the type, or the contours
        differ in their number of points.
    """
    return _geometry_to_trimesh(geometry, contour_type)


def structure_to_trimesh(
    geometry: PyGeometry,
    kind: str,
    link_distance: float = 1.0,
) -> list[trimesh.Trimesh]:
    """Meshes of one in-wall structure kind, one convex hull per cluster of its cloud.

    The clouds of ``kind`` on all frames are pooled. Points closer than
    ``link_distance`` are linked, every connected cluster becomes the convex hull
    of its points. A hull fills concave shapes (e.g. a crescent of calcium), it
    shows where and how large a structure is, not its exact outline.

    Parameters
    ----------
    geometry : PyGeometry
        Geometry whose frames carry the structure clouds.
    kind : str
        Structure kind, e.g. ``"calcification"``, ``"lipid"`` or a custom kind.
        ``"calcium"`` is read as ``"calcification"``.
    link_distance : float, optional
        Largest distance in mm between two points of one cluster.
        Default is ``1.0``.

    Returns
    -------
    list of trimesh.Trimesh
        One closed mesh per cluster, in the order of the first point of each
        cluster. Its vertices are the points that are corners of the hull, in
        the order of the points; points inside a flat side are no corners.
        Clusters with fewer than four points or lying in one plane are skipped.

    Raises
    ------
    ValueError
        If ``kind`` is ``"sidebranch"``, side branches are not meshed.
    """
    return _structure_to_trimesh(geometry, kind, link_distance)
