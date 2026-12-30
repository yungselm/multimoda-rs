"""
Type stubs for the multimodars Rust extension module.

These stubs describe the public interface of the compiled
``multimodars.multimodars`` extension so that type checkers (mypy, pyright)
and IDEs can offer autocompletion and type checking for downstream code.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any
import numpy as np
import trimesh

# Alignment log entry: (id, matched_to, rel_rot_deg, total_rot_deg, tx, ty, centroid_x, centroid_y)
# Rust: Vec<(u32, u32, f64, f64, f64, f64, f64)>
_AlignLog = list[tuple[int, int, float, float, float, float, float]]

# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class PyContourType:
    """Enumeration of supported intravascular contour types.

    Members:
        Lumen: The vessel lumen.
        Eem: External elastic membrane.
        Catheter: Imaging catheter artifact.
        Wall: Vessel wall (not visible on images, but created).
    """

    Lumen: PyContourType
    Eem: PyContourType
    Catheter: PyContourType
    Wall: PyContourType

    @property
    def name(self) -> str: ...
    @staticmethod
    def from_string(name: str) -> PyContourType: ...
    @staticmethod
    def all_types() -> list[PyContourType]: ...
    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...

# ---------------------------------------------------------------------------
# Core data classes
# ---------------------------------------------------------------------------

class PyContourPoint:
    """A single 3-D point on a contour or centerline.

    Attributes
    ----------
    frame_index : int
        Frame number in the acquisition sequence.
    point_index : int
        Index of this point within its contour.
    x : float
        X-coordinate in mm.
    y : float
        Y-coordinate in mm.
    z : float
        Z-coordinate in mm.
    aortic : bool
        ``True`` when the point is at an aortic position.
    """

    frame_index: int
    point_index: int
    x: float
    y: float
    z: float
    aortic: bool

    def __init__(
        self,
        frame_index: int,
        point_index: int,
        x: float,
        y: float,
        z: float,
        aortic: bool,
    ) -> None: ...
    def distance(self, other: PyContourPoint) -> float: ...
    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...

class PyContour:
    """A closed 3-D contour consisting of ordered contour points.

    Attributes
    ----------
    id : int
        Contour identifier.
    original_frame : int
        Frame index from which this contour originates.
    points : list of PyContourPoint
        Ordered list of contour points.
    centroid : tuple of float
        ``(x, y, z)`` centroid coordinates.
    aortic_thickness : float or None
        Aortic wall thickness at this contour, if available.
    pulmonary_thickness : float or None
        Pulmonary wall thickness at this contour, if available.
    kind : str
        String representation of the contour type (e.g. ``"Lumen"``).
    """

    id: int
    original_frame: int
    points: list[PyContourPoint]
    centroid: tuple[float, float, float]
    aortic_thickness: float | None
    pulmonary_thickness: float | None
    kind: str

    def __init__(
        self,
        id: int,
        original_frame: int,
        points: list[PyContourPoint],
        centroid: tuple[float, float, float],
        aortic_thickness: float | None,
        pulmonary_thickness: float | None,
        kind: str,
    ) -> None: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...
    def compute_centroid(self) -> None: ...
    def points_as_tuples(self) -> list[tuple[float, float, float]]: ...
    def find_farthest_points(
        self,
    ) -> tuple[tuple[PyContourPoint, PyContourPoint], float]: ...
    def find_closest_opposite(
        self,
    ) -> tuple[tuple[PyContourPoint, PyContourPoint], float]: ...
    def get_elliptic_ratio(self) -> float: ...
    def get_area(self) -> float: ...
    def rotate(self, angle_deg: float) -> PyContour: ...
    def translate(self, dx: float, dy: float, dz: float) -> PyContour: ...
    def sort_contour_points(self) -> PyContour: ...

class PyRecord:
    """Per-frame measurement record.

    Attributes
    ----------
    frame : int
        Frame number within the acquisition sequence.
    phase : str
        Cardiac phase: ``"D"`` for diastole or ``"S"`` for systole.
    measurement_1 : float or None
        Primary measurement value (e.g. aortic wall thickness).
    measurement_2 : float or None
        Secondary measurement value (e.g. pulmonary wall thickness).
    """

    frame: int
    phase: str
    measurement_1: float | None
    measurement_2: float | None

    def __init__(
        self,
        frame: int,
        phase: str,
        measurement_1: float | None,
        measurement_2: float | None,
    ) -> None: ...
    def __repr__(self) -> str: ...

class PyStructure:
    """A non-pipe structure of one frame (calcium, lipid, side branch, ...).

    In :class:`PyInputData` the points are the drawn contour. On a frame of a
    :class:`PyGeometry` they are the point cloud generated from it, which follows
    every rigid transform of its frame. A closed contour is jittered, an open
    side-branch arc (ends on the lumen border) is turned around its own axis,
    the in-plane line from the lumen centroid to the middle of the arc. It is
    never sorted, smoothed, interpolated or used for alignment.

    Attributes
    ----------
    kind : str
        ``"sidebranch"``, ``"calcification"``, ``"lipid"``, ``"macrophage"``, or
        any other name for a custom kind (e.g. ``"fibrous_cap"``). ``"branch"``
        and ``"calcium"`` are read as ``"sidebranch"`` and ``"calcification"``.
    closed : bool
        ``True`` for a closed contour, ``False`` for an open arc.
    points : list of PyContourPoint
        Contour points in drawing order, or the generated cloud.
    is_custom : bool
        ``True`` when ``kind`` is not a built-in kind.
    """

    kind: str
    closed: bool
    points: list[PyContourPoint]

    def __init__(
        self,
        kind: str,
        points: list[PyContourPoint] = ...,
        closed: bool = True,
    ) -> None: ...
    @property
    def is_custom(self) -> bool: ...
    @staticmethod
    def known_kinds() -> list[str]: ...
    def __repr__(self) -> str: ...
    def __len__(self) -> int: ...
    def rotate(
        self, angle_deg: float, center: tuple[float, float] | None = None
    ) -> PyStructure: ...
    def translate(self, dx: float, dy: float, dz: float) -> PyStructure: ...

class PyFrame:
    """A single intravascular imaging frame.

    Attributes
    ----------
    id : int
        Frame identifier.
    centroid : tuple of float
        ``(x, y, z)`` centroid of the frame.
    lumen : PyContour
        Lumen contour for this frame.
    extras : dict of str to PyContour
        Additional contour types keyed by name (e.g. ``"Eem"``, ``"Wall"``).
    reference_point : PyContourPoint or None
        Reference position used for alignment, if available.
    structures : list of PyStructure
        Point clouds of in-wall structures and side branches, they follow the
        frame's rigid transforms only.
    """

    id: int
    centroid: tuple[float, float, float]
    lumen: PyContour
    extras: dict[str, PyContour]
    reference_point: PyContourPoint | None
    structures: list[PyStructure]

    def __init__(
        self,
        id: int,
        centroid: tuple[float, float, float],
        lumen: PyContour,
        extras: dict[str, PyContour],
        reference_point: PyContourPoint | None,
        structures: list[PyStructure] = ...,
    ) -> None: ...
    def __repr__(self) -> str: ...
    def rotate(self, angle_deg: float) -> PyFrame: ...
    def translate(self, dx: float, dy: float, dz: float) -> PyFrame: ...
    def sort_frame_points(self) -> PyFrame: ...

class PyGeometry:
    """A full intravascular imaging geometry (sequence of frames).

    Attributes
    ----------
    frames : list of PyFrame
        Ordered list of imaging frames.
    label : str
        Human-readable label for this geometry.
    master_reference : int or None
        Original frame of the reference point that aligns this geometry to
        other geometries and to the CCTA centerline. ``None`` uses the most
        proximal reference. Setting a frame without a reference point raises
        ``ValueError``.
    """

    frames: list[PyFrame]
    label: str
    master_reference: int | None

    def __init__(
        self, frames: list[PyFrame], label: str, master_reference: int | None = None
    ) -> None: ...
    def reference_frames(self) -> list[int]: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...
    def get_contours_by_type(self, contour_type: str) -> list[PyContour]: ...
    def get_lumen_contours(self) -> list[PyContour]: ...
    def get_contours(self, contour_type: str) -> list[PyContour]: ...
    def rotate(self, angle_deg: float) -> PyGeometry: ...
    def translate(self, dx: float, dy: float, dz: float) -> PyGeometry: ...
    def smooth_frames(self) -> PyGeometry: ...
    def get_summary(self) -> tuple[float, float, float]: ...
    def center_to_contour(self, contour_type: PyContourType) -> PyGeometry: ...
    def get_frame_at_z(self, z: float) -> PyFrame: ...
    def get_frame_at_index(self, index: int) -> PyFrame: ...
    def replace_frame(self, index: int, frame: PyFrame) -> PyGeometry: ...
    def downsample(self, n_points: int) -> PyGeometry: ...
    def sort_frame_points(self) -> PyGeometry: ...

class PyGeometryPair:
    """A diastolic/systolic geometry pair.

    Attributes
    ----------
    geom_a : PyGeometry
        First geometry (typically diastolic).
    geom_b : PyGeometry
        Second geometry (typically systolic).
    label : str
        Human-readable label.

    Notes
    -----
    The pair keeps every frame of both geometries. Frames are matched by their
    offset from each geometry's master reference, see :meth:`overlap`.
    Analyses (:meth:`get_summary`, OBJ export) only use the overlapping frames.
    """

    geom_a: PyGeometry
    geom_b: PyGeometry
    label: str

    def __init__(self, geom_a: PyGeometry, geom_b: PyGeometry, label: str) -> None: ...
    def __repr__(self) -> str: ...
    def get_summary(
        self,
    ) -> tuple[
        tuple[tuple[float, float, float], tuple[float, float, float]], list[list[float]]
    ]: ...
    def overlap(self) -> tuple[tuple[int, int], tuple[int, int]]: ...
    def overlapping(self) -> PyGeometryPair: ...
    def set_master_references(
        self,
        master_a: int | None = None,
        master_b: int | None = None,
        range_rotation_deg: float = 90.0,
        step_rotation_deg: float = 0.5,
        sample_size: int = 500,
        postprocessing: bool = True,
    ) -> None: ...

class PyCenterlinePoint:
    """A point on a vessel centerline with its local normal vector.

    Attributes
    ----------
    contour_point : PyContourPoint
        Position of the centerline point in 3-D space.
    tangent : tuple of float
        Tangent vector ``(tx, ty, tz)`` at this centerline position.
    branch_id : int
        Branch identifier (0 for main vessel, 1+ for side branches).
    radius : float
        Local vessel radius at this centerline point, if available.
    """

    contour_point: PyContourPoint
    tangent: tuple[float, float, float]
    branch_id: int
    radius: float

    def __init__(
        self,
        contour_point: PyContourPoint,
        tangent: tuple[float, float, float],
    ) -> None: ...
    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...

class PyCenterline:
    """A vessel centerline consisting of ordered centerline points.

    Attributes
    ----------
    points : list of PyCenterlinePoint
        Ordered list of centerline points.
    branch_start_indices : list of int
        Index into ``points`` where each branch begins.  Entry ``k`` belongs to
        branch id ``k``. ``branch_start_indices[0]`` is always 0 (main vessel).
        A removed branch keeps its entry as an empty range, so use
        ``branch_ids()`` to list the branches that have points.
    """

    points: list[PyCenterlinePoint]
    branch_start_indices: list[int]

    def __init__(self, points: list[PyCenterlinePoint]) -> None: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...
    @staticmethod
    def from_contour_points(contour_points: list[PyContourPoint]) -> PyCenterline: ...
    def points_as_tuples(self) -> list[tuple[float, float, float]]: ...
    def calculate_branches(self, spacing_tolerance: float = 1.0) -> PyCenterline: ...
    def find_sharp_angles(self, branch_id: int, cos_threshold: float) -> list[int]:
        """Return global point_index values where the opening angle is sharp.

        Parameters
        ----------
        branch_id : int
            Branch to inspect (0 = main vessel).
        cos_threshold : float
            Cosine above which an angle is considered sharp.
            Use ``0.0`` for < 90°, ``0.5`` for < 60°, ``0.866`` for < 30°.

        Returns
        -------
        list[int]
            ``point_index`` values (indices into ``points``) where sharp
            angles were found, suitable for ``split_branch``.
        """
        ...

    def split_branch(self, branch_id: int, point_index: int) -> PyCenterline:
        """Split a branch at a point and return the updated centerline.

        Both resulting segments share the split point. Branches are re-sorted
        by descending length afterwards, so branch 0 is always the longest
        overall - the same invariant ``calculate_branches`` establishes.
        This reassigns branch ids, so split before labelling a mesh.

        Parameters
        ----------
        branch_id : int
        point_index : int
            Global index into ``points`` (as returned by ``find_sharp_angles``)
            where the split occurs. Must fall within `branch_id`'s own range.
        """
        ...

    def merge_branches(self, branch_id_a: int, branch_id_b: int) -> PyCenterline:
        """Merge two branches into one and return the updated centerline.

        Segments are joined at the closest endpoint pair. Branches are
        re-sorted by descending length afterwards, so branch 0 is always the
        longest overall - the same invariant ``calculate_branches`` establishes.
        This reassigns branch ids, so merge before labelling a mesh.

        Parameters
        ----------
        branch_id_a : int
        branch_id_b : int
        """
        ...

    def branch_ids(self) -> list[int]:
        """Ids of the branches that have points, ascending.

        A branch removed with ``remove_branches`` keeps its id (the other
        branches are not renumbered) but is left out here, so iterate over this
        rather than ``range(len(branch_start_indices))``.
        """
        ...

    def branch_parents(self) -> list[int | None]:
        """Parent branch of every branch, indexed by branch id.

        A side branch's parent is the lower-numbered branch holding the point
        nearest to its junction end. ``None`` for branch 0 and for removed
        branches.
        """
        ...

    def cut_branch(
        self,
        branch_id: int,
        position: tuple[float, float, float],
        keep: str = "proximal",
        tolerance: float = ...,
    ) -> PyCenterline:
        """Cut a branch at a position, which becomes its new end point.

        The position is projected onto the branch to place the cut, and the new
        end point lies exactly at it. Branches growing out of the dropped part
        are removed with their descendants, the others keep their ids.

        Parameters
        ----------
        branch_id : int
            Branch to cut.
        position : tuple[float, float, float]
            Cut position, e.g. the centroid of a discretized contour.
        keep : {"proximal", "distal"}
            Part that stays: before or after the cut, in the branch's point order.
        tolerance : float
            Largest allowed distance in mm of *position* from the branch.

        Raises
        ------
        ValueError
            If the branch does not exist or has a single point, *position* is
            further than *tolerance* from it, or the dropped part holds the
            junction of a side branch with its parent.
        """
        ...

    def remove_branches(self, branch_ids: list[int]) -> PyCenterline:
        """Remove branches together with every branch growing out of them.

        The other branches keep their ids: a removed branch keeps its entry in
        ``branch_start_indices`` as an empty range and drops out of
        ``branch_ids()``.

        Parameters
        ----------
        branch_ids : list of int
            Branches to remove.

        Raises
        ------
        ValueError
            If a branch is 0 (the main vessel) or not in the centerline.
        """
        ...

    def get_branch(self, branch_id: int, with_parents: bool = False) -> PyCenterline:
        """Return a new centerline containing only the points of one branch.

        All retained points are reassigned to branch_id=0 and
        branch_start_indices is reset to [0].

        Parameters
        ----------
        branch_id : int
            Branch to extract.
        with_parents : bool, default False
            Also include the parent branches from the start of branch 0 up to
            the junction, so frames aligned on a side branch can run
            proximally past its ostium into the parent vessel.

        Raises
        ------
        ValueError
            If branch_id does not exist in this centerline.
        """
        ...

    def remove_branch_overlap(self) -> PyCenterline:
        """Remove the run-alongside-main-branch prefix duplicated by every side branch.

        Some centerline export formats (e.g. VTP) write every branch starting
        from the vessel origin, so side branches share a common prefix with
        branch 0. This trims that prefix from each side branch, keeping the
        bifurcation junction point and the diverged portion. Branches that
        overlap branch 0 entirely are emptied (their id is kept, so the other
        branches keep theirs). The trim threshold is one mean
        inter-point spacing of branch 0.

        Returns
        -------
        PyCenterline
            New centerline with overlapping prefixes removed from all side
            branches.
        """
        ...

    def trim_start(self, mm: float) -> PyCenterline:
        """Trim `mm` of arc length off the start of branch 0.

        Useful when the main branch starts at the aortic inlet and the
        proximal region is outside the region of interest.

        Parameters
        ----------
        mm : float
            Arc-length in mm to remove from the start of branch 0.

        Returns
        -------
        PyCenterline
            New centerline with the inlet trimmed from branch 0.
        """
        ...

    def resample(self, spacing_mm: float) -> PyCenterline:
        """Resample every branch independently to even arc-length spacing.

        Interior points are linearly interpolated (position and radius)
        between the two nearest original points; tangents are recomputed
        afterwards. No interpolation occurs across a bifurcation.

        Parameters
        ----------
        spacing_mm : float
            Target arc-length spacing in mm between consecutive points.

        Returns
        -------
        PyCenterline
            New centerline resampled to even spacing per branch.
        """
        ...

    def smooth(self, sigma: float) -> PyCenterline:
        """Smooth centerline positions with a Gaussian kernel (per branch).

        `sigma` is the half-width in number of centerline points. A value of
        ``1.0`` is a gentle neighbourhood average; ``2-5`` removes noise while
        keeping the overall vessel path; larger values heavily round corners.
        Branches are processed independently so no smoothing bleeds across a
        bifurcation.

        Parameters
        ----------
        sigma : float
            Half-width of the Gaussian kernel in number of centerline points.

        Returns
        -------
        PyCenterline
            New centerline with smoothed positions and recomputed tangents.
        """
        ...

    def orient_by_max_z(self) -> PyCenterline:
        """Reverse branch 0 if its highest-z point isn't already at its start,
        then apply the same "closer end goes first" rule to every side branch,
        using branch 0 (post-reversal) as the reference.

        For centerlines with no anatomical reference to orient against, e.g.
        the aorta — use ``orient_to_reference`` instead whenever one is
        available. Only correct under the standard CT/DICOM convention where
        z increases toward the head, so the aortic root/valve is the
        highest-z point.

        Returns
        -------
        PyCenterline
            New centerline with all branches in canonical order.
        """
        ...

    def orient_to_reference(self, reference: PyCenterline) -> PyCenterline:
        """Reverse branch 0 so the end nearer `reference`'s branch 0 is its
        start, then apply the same rule to every side branch.

        Any side branches `reference` has are ignored so a stray one can't
        skew the distance check — only `reference`'s branch 0 is ever
        measured against. Distance to `reference` is the minimum distance to
        any point of its branch 0, not a single fixed point — e.g. for a
        coronary centerline, `reference` would be the aorta centerline, not
        one ostium point.

        Parameters
        ----------
        reference : PyCenterline
            Centerline to orient towards (e.g. the aorta, for a coronary
            centerline).

        Returns
        -------
        PyCenterline
            New centerline with all branches in canonical order.
        """
        ...

class PyInputData:
    """Intravascular imaging input data for one cardiac phase.

    Attributes
    ----------
    lumen : list of PyContour
        Vessel lumen contours.
    eem : list of PyContour or None
        EEM (external elastic membrane) contours.
    record : list of PyRecord or None
        Metadata records.
    reference_points : list of PyContourPoint
        All reference points, at most one per frame, ``frame_index`` numbered
        like the lumen ``original_frame``.
    master_reference : int or None
        Original frame of the master reference. ``None`` uses the most
        proximal reference.
    diastole : bool
        ``True`` when the data corresponds to the diastolic phase.
    label : str
        Human-readable label for this dataset.
    structures : list of PyStructure
        Drawn contours of in-wall structures and side branches, point
        ``frame_index`` numbered like the lumen ``original_frame``. Building
        the geometry turns each into a point cloud on that frame. In-wall
        contours must be closed.
    """

    lumen: list[PyContour]
    eem: list[PyContour] | None
    record: list[PyRecord] | None
    reference_points: list[PyContourPoint]
    master_reference: int | None
    diastole: bool
    label: str
    structures: list[PyStructure]

    def __init__(
        self,
        lumen: list[PyContour],
        eem: list[PyContour] | None,
        record: list[PyRecord] | None,
        reference_points: list[PyContourPoint],
        diastole: bool,
        label: str,
        structures: list[PyStructure] = ...,
        master_reference: int | None = None,
    ) -> None: ...
    def __repr__(self) -> str: ...

# ---------------------------------------------------------------------------
# CCTA mesh labelling and scaling functions
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Processing functions — from CSV files
# ---------------------------------------------------------------------------

def from_file_full(
    input_path_ab: str,
    input_path_cd: str,
    labels: list[str] | None = ...,
    step_rotation_deg: float = ...,
    range_rotation_deg: float = ...,
    sample_size: int = ...,
    image_center: tuple[float, float] = ...,
    radius: float = ...,
    n_points: int = ...,
    write_obj: bool = ...,
    watertight: bool = ...,
    contour_types: list[PyContourType] | None = ...,
    output_path_ab: str = ...,
    output_path_cd: str = ...,
    output_path_ac: str = ...,
    output_path_bd: str = ...,
    interpolation_steps: int = ...,
    bruteforce: bool = ...,
    smooth: bool = ...,
    postprocessing: bool = ...,
    master_references: list[int | None] | None = ...,
) -> tuple[
    PyGeometryPair,
    PyGeometryPair,
    PyGeometryPair,
    PyGeometryPair,
    tuple[_AlignLog, _AlignLog, _AlignLog, _AlignLog],
]: ...
def from_file_doublepair(
    input_path_ab: str,
    input_path_cd: str,
    labels: list[str] | None = ...,
    step_rotation_deg: float = ...,
    range_rotation_deg: float = ...,
    sample_size: int = ...,
    image_center: tuple[float, float] = ...,
    radius: float = ...,
    n_points: int = ...,
    write_obj: bool = ...,
    watertight: bool = ...,
    contour_types: list[PyContourType] | None = ...,
    output_path_ab: str = ...,
    output_path_cd: str = ...,
    interpolation_steps: int = ...,
    bruteforce: bool = ...,
    smooth: bool = ...,
    postprocessing: bool = ...,
    master_references: list[int | None] | None = ...,
) -> tuple[
    PyGeometryPair,
    PyGeometryPair,
    tuple[_AlignLog, _AlignLog, _AlignLog, _AlignLog],
]: ...
def from_file_singlepair(
    input_path: str,
    labels: list[str] | None = ...,
    step_rotation_deg: float = ...,
    range_rotation_deg: float = ...,
    sample_size: int = ...,
    image_center: tuple[float, float] = ...,
    radius: float = ...,
    n_points: int = ...,
    write_obj: bool = ...,
    watertight: bool = ...,
    contour_types: list[PyContourType] | None = ...,
    output_path: str = ...,
    interpolation_steps: int = ...,
    bruteforce: bool = ...,
    smooth: bool = ...,
    postprocessing: bool = ...,
    master_references: list[int | None] | None = ...,
) -> tuple[PyGeometryPair, tuple[_AlignLog, _AlignLog]]: ...
def from_file_single(
    input_path: str,
    labels: list[str] | None = ...,
    diastole: bool = ...,
    step_rotation_deg: float = ...,
    range_rotation_deg: float = ...,
    sample_size: int = ...,
    image_center: tuple[float, float] = ...,
    radius: float = ...,
    n_points: int = ...,
    write_obj: bool = ...,
    watertight: bool = ...,
    contour_types: list[PyContourType] | None = ...,
    output_path: str = ...,
    bruteforce: bool = ...,
    smooth: bool = ...,
    master_references: list[int | None] | None = ...,
) -> tuple[PyGeometry, _AlignLog]: ...

# ---------------------------------------------------------------------------
# Processing functions — from PyInputData arrays
# ---------------------------------------------------------------------------

def from_array_full(
    input_data_a: PyInputData,
    input_data_b: PyInputData,
    input_data_c: PyInputData,
    input_data_d: PyInputData,
    step_rotation_deg: float = ...,
    range_rotation_deg: float = ...,
    sample_size: int = ...,
    image_center: tuple[float, float] = ...,
    radius: float = ...,
    n_points: int = ...,
    write_obj: bool = ...,
    watertight: bool = ...,
    contour_types: list[PyContourType] | None = ...,
    output_path_ab: str = ...,
    output_path_cd: str = ...,
    output_path_ac: str = ...,
    output_path_bd: str = ...,
    interpolation_steps: int = ...,
    bruteforce: bool = ...,
    smooth: bool = ...,
    postprocessing: bool = ...,
    master_references: list[int | None] | None = ...,
) -> tuple[
    PyGeometryPair,
    PyGeometryPair,
    PyGeometryPair,
    PyGeometryPair,
    tuple[_AlignLog, _AlignLog, _AlignLog, _AlignLog],
]: ...
def from_array_doublepair(
    input_data_a: PyInputData,
    input_data_b: PyInputData,
    input_data_c: PyInputData,
    input_data_d: PyInputData,
    step_rotation_deg: float = ...,
    range_rotation_deg: float = ...,
    sample_size: int = ...,
    image_center: tuple[float, float] = ...,
    radius: float = ...,
    n_points: int = ...,
    write_obj: bool = ...,
    watertight: bool = ...,
    contour_types: list[PyContourType] | None = ...,
    output_path_ab: str = ...,
    output_path_cd: str = ...,
    interpolation_steps: int = ...,
    bruteforce: bool = ...,
    smooth: bool = ...,
    postprocessing: bool = ...,
    master_references: list[int | None] | None = ...,
) -> tuple[
    PyGeometryPair,
    PyGeometryPair,
    tuple[_AlignLog, _AlignLog, _AlignLog, _AlignLog],
]: ...
def from_array_singlepair(
    input_data_a: PyInputData,
    input_data_b: PyInputData,
    step_rotation_deg: float = ...,
    range_rotation_deg: float = ...,
    sample_size: int = ...,
    image_center: tuple[float, float] = ...,
    radius: float = ...,
    n_points: int = ...,
    write_obj: bool = ...,
    watertight: bool = ...,
    contour_types: list[PyContourType] | None = ...,
    output_path: str = ...,
    interpolation_steps: int = ...,
    bruteforce: bool = ...,
    smooth: bool = ...,
    postprocessing: bool = ...,
    master_references: list[int | None] | None = ...,
) -> tuple[PyGeometryPair, tuple[_AlignLog, _AlignLog]]: ...
def from_array_single(
    input_data: PyInputData,
    step_rotation_deg: float = ...,
    range_rotation_deg: float = ...,
    sample_size: int = ...,
    image_center: tuple[float, float] = ...,
    radius: float = ...,
    n_points: int = ...,
    write_obj: bool = ...,
    watertight: bool = ...,
    contour_types: list[PyContourType] | None = ...,
    output_path: str = ...,
    bruteforce: bool = ...,
    smooth: bool = ...,
    master_references: list[int | None] | None = ...,
) -> tuple[PyGeometry, _AlignLog]: ...

# ---------------------------------------------------------------------------
# Alignment functions
# ---------------------------------------------------------------------------

def align_three_point(
    centerline: PyCenterline,
    geometry: PyGeometryPair | PyGeometry,
    main_ref_pt: tuple[float, float, float],
    counterclockwise_ref_pt: tuple[float, float, float],
    clockwise_ref_pt: tuple[float, float, float],
    angle_step_deg: float = ...,
    write: bool = ...,
    watertight: bool = ...,
    interpolation_steps: int = ...,
    output_dir: str = ...,
    contour_types: list[PyContourType] | None = ...,
    case_name: str = ...,
    align_wall_anomalous: bool = ...,
) -> tuple[PyGeometryPair | PyGeometry, float, float]: ...
def align_manual(
    centerline: PyCenterline,
    geometry: PyGeometryPair | PyGeometry,
    rotation_angle_deg: float,
    ref_point: tuple[float, float, float],
    write: bool = ...,
    watertight: bool = ...,
    interpolation_steps: int = ...,
    output_dir: str = ...,
    contour_types: list[PyContourType] | None = ...,
    case_name: str = ...,
    align_wall_anomalous: bool = ...,
) -> tuple[PyGeometryPair | PyGeometry, float, float]: ...
def align_combined(
    centerline: PyCenterline,
    geometry: PyGeometryPair | PyGeometry,
    main_ref_pt: tuple[float, float, float],
    counterclockwise_ref_pt: tuple[float, float, float],
    clockwise_ref_pt: tuple[float, float, float],
    points: list[tuple[float, float, float]],
    angle_step_deg: float = ...,
    angle_range_deg: float = ...,
    index_range: int = ...,
    write: bool = ...,
    watertight: bool = ...,
    interpolation_steps: int = ...,
    output_dir: str = ...,
    contour_types: list[PyContourType] | None = ...,
    case_name: str = ...,
    align_wall_anomalous: bool = ...,
) -> tuple[PyGeometryPair | PyGeometry, float, float]: ...

# ---------------------------------------------------------------------------
# OBJ export
# ---------------------------------------------------------------------------

def to_obj(
    geometry: PyGeometry,
    output_path: str,
    watertight: bool = ...,
    contour_types: list[PyContourType] | None = ...,
    filename_prefix: str = ...,
) -> None: ...

# ---------------------------------------------------------------------------
# VTP centerline reader
# ---------------------------------------------------------------------------

def read_centerline_vtp(path: str) -> PyCenterline: ...
def write_centerline_vtp(centerline: PyCenterline, path: str) -> None: ...
def numpy_to_centerline(
    arr: np.ndarray | list[list[float]], aortic: bool = ...
) -> PyCenterline: ...

# The computation behind multimodars.find_sharp_angles.
def find_sharp_angles(
    cl: PyCenterline, branch_id: int, cos_threshold: float = ...
) -> list[int]: ...

# ---------------------------------------------------------------------------
# Converters
# ---------------------------------------------------------------------------

# The computation behind the functions of the same name in
# multimodars._converters.
def to_array(generic: object) -> np.ndarray | dict | tuple[dict, dict]: ...
def numpy_to_inputdata(
    lumen_arr: np.ndarray | None,
    reference_points: np.ndarray | None,
    diastole: object,
    record: np.ndarray | None = ...,
    eem_arr: np.ndarray | None = ...,
    label: str | None = ...,
    structures: Mapping[str, np.ndarray] | None = ...,
    master_reference: int | None = ...,
) -> PyInputData: ...
def numpy_to_geometry(
    lumen_arr: np.ndarray | None,
    eem_arr: np.ndarray | None = ...,
    catheter_arr: np.ndarray | None = ...,
    wall_arr: np.ndarray | None = ...,
    reference_arr: np.ndarray | None = ...,
    label: str = ...,
    structures: Mapping[str, np.ndarray] | None = ...,
    master_reference: int | None = ...,
) -> PyGeometry: ...
def array_to_pyinputdata(
    lumen: object = ...,
    eem: object = ...,
    records: object = ...,
    reference: object = ...,
    diastole: object = ...,
    label: object = ...,
    structures: Mapping[str, np.ndarray] | None = ...,
) -> PyInputData: ...
def geometry_to_frames_array(
    geometry: PyGeometry,
) -> dict[str, dict[str, np.ndarray]]: ...
def geometry_to_trimesh(
    geometry: PyGeometry, contour_type: PyContourType | None = ...
) -> trimesh.Trimesh: ...
def structure_to_trimesh(
    geometry: PyGeometry, kind: str, link_distance: float = ...
) -> list[trimesh.Trimesh]: ...

# The computation behind the functions of the same name in
# multimodars.ccta.centerline_prep.
def load_centerline(
    source: PyCenterline | Path | str | np.ndarray,
    name: str,
) -> PyCenterline:
    """Load a centerline from any supported source.

    Parameters
    ----------
    source : PyCenterline, Path, str, or numpy.ndarray
        A ``.vtp`` file path, a CSV file path (comma-delimited, columns
        x, y, z), an existing ``PyCenterline`` (returned as-is), or an
        ``(N, 3)`` array of points.
    name : str
        Label used in log output (e.g. ``"Aorta"``, ``"RCA"``, ``"LCA"``).

    Returns
    -------
    PyCenterline
        The loaded centerline, unprepared - pass it to
        :func:`prepare_centerline` next.
    """
    ...

def prepare_centerline(
    centerline: PyCenterline,
    ref_centerline: PyCenterline | None = ...,
    spacing_mm: float | None = ...,
    branch_spacing_tolerance: float = ...,
    rm_start_mm: float = ...,
    smooth_sigma: float = ...,
) -> PyCenterline:
    """Run the standard branch/order/smooth prep pipeline on a centerline.

    *ref_centerline* doubles as the "is this a coronary?" signal: the aorta has
    no upstream reference to orient against, while a coronary (RCA/LCA) orients
    towards the aorta's branch 0. Applies, in order:

    1. ``calculate_branches(branch_spacing_tolerance)`` - only when
       *ref_centerline* is given (i.e. *centerline* is a coronary) and
       *centerline* does not already carry branch structure (e.g. it came
       from a ``.vtp`` file, which reports its branches directly). The aorta
       (*ref_centerline* is ``None``) never needs branch detection.
    2. ``remove_branch_overlap()`` - trims the run-alongside-main-branch prefix
       some centerline export formats (e.g. VTP) attach to every side branch.
       A no-op for a single-branch centerline.
    3. ``trim_start(rm_start_mm)`` - only if ``rm_start_mm > 0``.
    4. ``resample(spacing_mm)`` - only if ``spacing_mm`` is given.
    5. ``orient_to_reference(ref_centerline)`` if *ref_centerline* is given,
       otherwise ``orient_by_max_z()`` - normalise branch ordering.
    6. ``smooth(smooth_sigma)`` - only if ``smooth_sigma > 0``.

    Parameters
    ----------
    centerline : PyCenterline
        Centerline to prepare, e.g. the output of :func:`load_centerline`.
    ref_centerline : PyCenterline, optional
        Reference centerline to orient towards (e.g. the aorta, for a
        coronary centerline). ``None`` (default) means *centerline* has no
        reference (e.g. it is the aorta itself).
    spacing_mm : float, optional
        Target arc-length spacing in mm passed to ``resample``. ``None``
        (default) skips resampling.
    branch_spacing_tolerance : float, optional
        Passed to ``calculate_branches`` when branch extraction is needed.
        Default ``2.0``.
    rm_start_mm : float, optional
        Arc-length in mm to trim from the start of branch 0 (e.g. the aortic
        inlet region). Default ``0.0`` (no trim).
    smooth_sigma : float, optional
        Half-width of the Gaussian smoothing kernel in number of centerline
        points. Default ``2.5``. Set to ``0.0`` to skip smoothing.

    Returns
    -------
    PyCenterline
        The prepared centerline.
    """
    ...

# ---------------------------------------------------------------------------
# CCTA mesh labelling and scaling functions
# ---------------------------------------------------------------------------

def remove_occluded_points(
    vertices: list[tuple[float, float, float]],
    faces: list[list[int]],
    points: list[tuple[float, float, float]],
    centerline_coronary: PyCenterline,
    centerline_aorta: PyCenterline,
    range_mm: float,
    step_size_mm: float = ...,
    tol: float = ...,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]: ...
def adjust_radius_centerline_morphing(
    centerline: PyCenterline,
    points: list[tuple[float, float, float]],
    radius_adjustment_mm: float,
) -> list[tuple[float, float, float]]: ...
def find_points_by_cl_region(
    centerline: PyCenterline,
    branch_id: int,
    frames: list[PyFrame],
    branch_points: dict[int, list[tuple[float, float, float]]],
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[float, float, float]],
    list[tuple[float, float, float]],
    list[tuple[float, float, float]],
]:
    """Split a vessel's labelled vertices along the pullback path of *branch_id*.

    Returns ``(proximal, distal, anomalous, off_path)``: the path vertices
    before, after and inside the segment the frames cover, and every vertex
    off the path (other branches, parent vessels beyond the junction).
    """
    ...

def clean_outlier_points(
    points_to_cleanup: list[tuple[float, float, float]],
    reference_points: list[tuple[float, float, float]],
    neighborhood_radius: float,
    min_neigbor_ratio: float,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]: ...
def find_proximal_distal_scaling(
    anomalous_points: list[tuple[float, float, float]],
    n_proximal: int,
    n_distal: int,
    centerline: PyCenterline,
    proximal_reference: list[tuple[float, float, float]],
    distal_reference: list[tuple[float, float, float]],
) -> tuple[float, float]: ...
def find_aortic_scaling(
    intramural_points: list[tuple[float, float, float]],
    reference_points: list[tuple[float, float, float]],
    centerline: PyCenterline,
) -> float: ...
def scale_region_centerline_morphing(
    mesh: trimesh.Trimesh,
    region_points: Collection,
    centerline: PyCenterline,
    radius_adjustment_mm: float,
    branch_points: dict[int, list] | None = ...,
) -> trimesh.Trimesh: ...
def find_distal_and_proximal_scaling(
    frames: list[PyFrame],
    centerline: PyCenterline,
    results: dict,
    dist_range: int = ...,
    prox_range: int = ...,
) -> tuple[float, float]: ...
def find_aorta_scaling(
    frames: list[PyFrame],
    cl_aorta: PyCenterline,
    results: dict,
    vessel: str | None = ...,
) -> float: ...
def find_aortic_wall_scaling(
    frames: list[PyFrame],
    cl_aorta: PyCenterline,
    results: dict,
) -> float: ...
def sync_results_to_mesh(
    results: dict,
    old_mesh: trimesh.Trimesh,
    new_mesh: trimesh.Trimesh,
) -> dict: ...
def sync_tree_to_mesh(
    tree: PyDiscretizedVesselTree,
    old_mesh: trimesh.Trimesh,
    new_mesh: trimesh.Trimesh,
    k: int = ...,
) -> PyDiscretizedVesselTree: ...
def label_geometry(
    path_ccta_geometry: object,
    centerline_aorta: PyCenterline,
    centerline_rca: PyCenterline,
    centerline_lca: PyCenterline,
    acute_takeoff_rca: bool = ...,
    acute_takeoff_lca: bool = ...,
    range_mm_takeoff_rca: float = ...,
    range_mm_takeoff_lca: float = ...,
    step_size_mm: float = ...,
    bounding_sphere_radius_mm_rca: float = ...,
    bounding_sphere_radius_mm_lca: float = ...,
    tolerance_float: float = ...,
) -> dict: ...
def label_branches(
    centerline: PyCenterline,
    results: dict,
    vessel: str | None = ...,
    bounding_sphere_radius_mm: float = ...,
) -> dict: ...
def label_branches_pair(
    rca_cl: PyCenterline,
    lca_cl: PyCenterline,
    results: dict,
    bounding_sphere_radius_mm: float = ...,
) -> dict: ...
def vessel_of_centerline(results: dict, centerline: PyCenterline) -> str: ...
def label_anomalous_region(
    centerline: PyCenterline,
    frames: list[PyFrame],
    results: dict,
    branch_id: int = ...,
) -> dict: ...
def find_centerline_bounded_points(
    centerline: PyCenterline,
    points: list[tuple[float, float, float]],
    radius: float,
) -> list[tuple[float, float, float]]: ...
def find_aortic_points(
    vertices: list[tuple[float, float, float]],
    points_a: list[tuple[float, float, float]],
    points_b: list[tuple[float, float, float]],
) -> list[tuple[float, float, float]]: ...
def final_reclassification(
    vertices: list[tuple[float, float, float]],
    faces: list[list[int]],
    rca_points: list[tuple[float, float, float]],
    lca_points: list[tuple[float, float, float]],
    rca_removed_points: list[tuple[float, float, float]],
    lca_removed_points: list[tuple[float, float, float]],
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[float, float, float]],
    list[tuple[float, float, float]],
    list[tuple[float, float, float]],
    list[tuple[float, float, float]],
]: ...
def build_adjacency_map(
    faces: list[list[int]],
) -> dict[int, set[int]]: ...
def keep_largest_connected_component(
    vertices: list[tuple[float, float, float]],
    faces: list[list[int]],
    points: list[tuple[float, float, float]],
) -> list[tuple[float, float, float]]: ...
def fix_mesh_winding(
    faces: list[list[int]],
) -> list[list[int]]: ...
def fill_holes_fan(
    vertices: list[tuple[float, float, float]],
    faces: list[list[int]],
) -> tuple[list[tuple[float, float, float]], list[list[int]]]: ...

# ---------------------------------------------------------------------------
# The CCTA workflow in four calls
#
# The computation behind the functions of the same name in multimodars.ccta.
# ---------------------------------------------------------------------------

def label(
    path_ccta_geometry: Path | str | trimesh.Trimesh,
    path_centerline_aorta: Path | str | PyCenterline | np.ndarray,
    path_centerline_rca: Path | str | PyCenterline | np.ndarray,
    path_centerline_lca: Path | str | PyCenterline | np.ndarray,
    aligned_frames: list[PyFrame],
    acute_takeoff_rca: bool = ...,
    acute_takeoff_lca: bool = ...,
    range_mm_takeoff_rca: float = ...,
    range_mm_takeoff_lca: float = ...,
    step_size_mm: float = ...,
    bounding_sphere_radius_mm_rca: float = ...,
    bounding_sphere_radius_mm_lca: float = ...,
    tolerance_float: float = ...,
    branch_id: int = ...,
    bounding_sphere_radius_mm_branches: float = ...,
) -> tuple[dict, PyCenterline, PyCenterline, PyCenterline]: ...
def scale(
    results: dict,
    cl_vessel: PyCenterline,
    cl_aorta: PyCenterline,
    aligned_frames: list[PyFrame],
    vessel: str | None = ...,
) -> dict: ...
def stitch(
    results: dict,
    geometry: PyGeometry,
    region_remove: list[str] | str | None = ...,
    prox_start_mode: str = ...,
    dist_start_mode: str = ...,
    tree: PyDiscretizedVesselTree | None = ...,
    centerlines: Mapping[str, PyCenterline] | None = ...,
    branch_cut_slices: Mapping[tuple[str, int], int] | None = ...,
    proximal_cut_slice: int | None = ...,
    distal_cut_slice: int | None = ...,
) -> dict: ...
def create_wall_mesh(
    frames: list[PyFrame] | None,
    cl_aorta: PyCenterline,
    cl_rca: PyCenterline,
    cl_lca: PyCenterline,
    results: dict,
    aortic_scaling: float | None = ...,
    coronary_scaling: float = ...,
) -> dict: ...

# ---------------------------------------------------------------------------
# After the stitch: closing holes, repairing, remeshing and smoothing
# ---------------------------------------------------------------------------

def manual_hole_fill(mesh: trimesh.Trimesh) -> trimesh.Trimesh: ...
def fix_and_remesh_stitched_mesh(
    mesh: trimesh.Trimesh,
    *,
    target_edge_length_mm: float | None = ...,
    remesh_iterations: int = ...,
    verbose: bool = ...,
) -> trimesh.Trimesh: ...
def postprocess_stitched_mesh(
    mesh: trimesh.Trimesh,
    *,
    target_edge_length_mm: float | None = ...,
    remesh_iterations: int = ...,
    lamb: float = ...,
    nu: float = ...,
    verbose: bool = ...,
) -> trimesh.Trimesh: ...

# ---------------------------------------------------------------------------
# Geometry files
# ---------------------------------------------------------------------------

def read_mesh(path: Path | str) -> trimesh.Trimesh: ...
def centerline_to_obj(cl: PyCenterline, filename: Path | str) -> None: ...
def export_section_stl(
    results: dict,
    type: str = ...,
    output_dir: Path | str | None = ...,
) -> None: ...
def cut_mesh_at_contour(
    vertices: list[tuple[float, float, float]],
    faces: list[list[int]],
    contour: PyContour,
    keep: str = ...,
    search_radius_factor: float = ...,
    snap_fraction: float = ...,
) -> tuple[
    list[tuple[float, float, float]],
    list[list[int]],
    list[int],
    int,
    list[list[int]],
    list[int | None],
    str,
]: ...
def remove_labeled_points_from_mesh(
    results: dict,
    region_keys: list[str] | str | None = ...,
    target_boundaries: int | None = ...,
) -> dict: ...
def keep_labeled_points_from_mesh(
    results: dict,
    region_key: str | list[str],
    target_boundaries: int | None = ...,
) -> dict: ...
def extract_region_with_border_faces(
    mesh: trimesh.Trimesh,
    region_points: list | np.ndarray,
) -> trimesh.Trimesh: ...
def remove_branch(
    results: dict,
    centerline: PyCenterline,
    branch_id: int,
    fill_hole: bool = ...,
) -> tuple[dict, PyCenterline]: ...
def cut_at_slice(
    results: dict,
    tree: PyDiscretizedVesselTree,
    centerline: PyCenterline,
    vessel: str,
    slice_idx: int,
    branch_id: int = ...,
    keep: str = ...,
    search_radius_factor: float = ...,
    snap_fraction: float = ...,
) -> tuple[dict, PyCenterline, trimesh.Trimesh]: ...

class LabelledCut:
    """A labelled mesh cut by :func:`cut_labelled_mesh`.

    Attributes
    ----------
    results : dict
        The results with the cut ``"mesh"`` and every vertex list updated to it.
    ring : list of (float, float, float)
        The ring vertices on the plane, in order.
    cap : trimesh.Trimesh or None
        The cap closing the ring (ring in order, then the centre), or ``None``
        when the cut was left open.
    kept_side : str
        ``"proximal"`` or ``"distal"``, the side that stayed.
    n_kept : int
        Vertices of the input mesh that stayed.
    """

    results: dict
    ring: list[tuple[float, float, float]]
    cap: trimesh.Trimesh | None
    kept_side: str
    n_kept: int
    def __init__(
        self,
        results: dict,
        ring: list[tuple[float, float, float]],
        cap: trimesh.Trimesh | None,
        kept_side: str,
        n_kept: int,
    ) -> None: ...
    def __repr__(self) -> str: ...

def cut_labelled_mesh(
    results: dict,
    contour: PyContour,
    keep: str,
    search_radius_factor: float = ...,
    snap_fraction: float = ...,
    cap: bool = ...,
) -> LabelledCut: ...
def open_boundary_edges(faces: np.ndarray | list[list[int]]) -> np.ndarray: ...
def order_boundary_rings(
    faces: np.ndarray | list[list[int]],
    vertices: np.ndarray | list,
    seeds: Collection[int] | np.ndarray | None = ...,
    target_n: int | None = ...,
) -> list[list[int]]: ...
def clean_open_boundary(
    faces: np.ndarray | list[list[int]],
    vertices: np.ndarray | list,
    seeds: Collection[int] | np.ndarray | None,
    target_n: int | None = ...,
    despike_cos: float = ...,
    max_rounds: int = ...,
) -> tuple[set[int], list[list[int]]]: ...
def fill_ring_on_vessel_wall(
    mesh: trimesh.Trimesh,
    ring: list[int] | np.ndarray,
    axis: np.ndarray | list,
) -> tuple[trimesh.Trimesh, np.ndarray]: ...

# ---------------------------------------------------------------------------
# Stitching: plane helpers, boundary rings, end cuts, side branches and the stitch
#
# The computation behind the private functions of ``multimodars.ccta.stitching``.
# A ring is a list of ``(x, y, z)`` tuples in walk order; a function that changes
# the mesh returns the new mesh.
# ---------------------------------------------------------------------------

_Point = tuple[float, float, float]
_Points = list[_Point] | np.ndarray

def plane_normal_svd(pts: _Points) -> np.ndarray: ...
def clamp_to_plane(
    points: _Points,
    plane_origin: _Point | np.ndarray,
    plane_normal: np.ndarray | list[float],
    overshoot: float = ...,
) -> list[_Point]: ...
def shift_plane_clear_of(
    origin: _Point | np.ndarray,
    normal: np.ndarray | list[float],
    points: _Points,
    outward: np.ndarray | list[float],
    overshoot: float,
) -> tuple[np.ndarray, np.ndarray, float]: ...
def enforce_layer_gap_from_plane(
    mesh: trimesh.Trimesh,
    seed_indices: Collection[int] | np.ndarray,
    plane_origin: _Point | np.ndarray,
    plane_normal: np.ndarray | list[float],
    layer_step_mm: float = ...,
    n_rings: int = ...,
) -> trimesh.Trimesh: ...
def fast_fix_normals(mesh: trimesh.Trimesh) -> None: ...
def boundary_rings(results: dict, mesh: trimesh.Trimesh) -> list[list[_Point]]: ...
def assign_rings_to_ends(
    rings: list[list[_Point]],
    prox_centroid: _Point | np.ndarray,
    dist_centroid: _Point | np.ndarray,
) -> tuple[list[_Point], list[_Point], list[int]]: ...
def ring_calibre(pts: _Points) -> float: ...
def smooth_ring_preserving_size(
    points: _Points, iterations: int = ..., alpha: float = ...
) -> list[_Point]: ...
def redistribute_ring_evenly(
    points: _Points, n_out: int | None = ...
) -> list[_Point]: ...
def toward_aorta(
    ring_centroid: _Point | np.ndarray,
    aorta_pts: _Points | None,
    fallback: np.ndarray | list[float] | None,
) -> tuple[np.ndarray | None, str]: ...
def condition_ostium_ring(
    mesh: trimesh.Trimesh,
    ring: _Points,
    prox_centroid: _Point | np.ndarray,
    iv_frame_pts: list[PyContourPoint] | None,
    outward: np.ndarray | list[float] | None,
    angle_threshold_deg: float,
    overshoot: float,
    aorta_pts: _Points | None = ...,
) -> tuple[list[_Point], trimesh.Trimesh]: ...
def fit_open_spline_ring(points: _Points, smoothing: float = ...) -> list[_Point]: ...
def blend_half_seams(
    half_a: _Points,
    half_b: _Points,
    seam_points_a: int,
    seam_points_b: int,
) -> tuple[list[_Point], np.ndarray]: ...
def condition_ostium_ring_two_half(
    mesh: trimesh.Trimesh,
    ring: _Points,
    prox_centroid: _Point | np.ndarray,
    iv_frame_pts: list[PyContourPoint] | None,
    aortic_thickness: float | None,
    clamp_overshoot: float,
    angle_threshold_deg: float = ...,
    smoothing: float | None = ...,
    taper_layers: int = ...,
    seam_points_a: int = ...,
    seam_points_b: int = ...,
) -> tuple[list[_Point], trimesh.Trimesh, np.ndarray | None]: ...
def carry_ring_weights(
    ring: _Points, weights: np.ndarray | list[float], new_ring: _Points
) -> np.ndarray: ...
def densify_boundary(
    mesh: trimesh.Trimesh, ring: _Points, target_n: int
) -> tuple[trimesh.Trimesh, list[_Point]]: ...
def order_points_list(mesh: trimesh.Trimesh, points: _Points) -> list[_Point]: ...
def adjust_start_point_by_z(boundary_pts: _Points) -> list[_Point]: ...
def rotate_to_nearest_iv(
    boundary_pts: _Points, iv_pt: PyContourPoint
) -> list[_Point]: ...
def fix_ring_direction_by_distance(
    boundary_pts: _Points, iv_pts: list[PyContourPoint], point_step: int
) -> list[_Point]: ...
def fix_ring_direction_by_winding(
    boundary_pts: _Points, iv_pts: list[PyContourPoint]
) -> list[_Point]: ...
def ring_is_ostium(ring: _Points, results: dict, min_fraction: float = ...) -> bool: ...
def prepare_prox_dist_boundary_pts(
    mesh: trimesh.Trimesh,
    results: dict,
    prox_centroid: _Point | np.ndarray,
    dist_centroid: _Point | np.ndarray,
    proximal_is_ostium: bool | None = ...,
    proximal_iv_frame_pts: list[PyContourPoint] | None = ...,
    ostium_angle_threshold_deg: float = ...,
    clamp_overshoot: float = ...,
    target_n: int | None = ...,
    prox_outward: np.ndarray | list[float] | None = ...,
    prox_start_mode: str = ...,
    proximal_aortic_thickness: float | None = ...,
    seam_points_a: int = ...,
    seam_points_b: int = ...,
    clean_ends: Collection[str] | None = ...,
) -> tuple[list[_Point], list[_Point], trimesh.Trimesh, np.ndarray | None]: ...
def cut_clean_ends(
    mesh: trimesh.Trimesh,
    results: dict,
    tree: PyDiscretizedVesselTree,
    prox_centroid: _Point | np.ndarray,
    dist_centroid: _Point | np.ndarray,
    proximal_is_ostium: bool | None,
    proximal_cut_slice: int | None = ...,
    distal_cut_slice: int | None = ...,
) -> tuple[trimesh.Trimesh, dict, dict[str, int], bool]: ...
def end_target(
    results: dict,
    tree: PyDiscretizedVesselTree,
    end: str,
    ring: _Points,
) -> tuple[str, int, int | None]: ...
def side_branch_targets(
    ccta_mesh: trimesh.Trimesh, results: dict, tree: PyDiscretizedVesselTree
) -> list[tuple[str, int]]: ...
def reconnect_side_branches_report(
    ccta_mesh: trimesh.Trimesh,
    iv_mesh: trimesh.Trimesh,
    iv_frames: list[PyFrame],
    results: dict,
    tree: PyDiscretizedVesselTree,
    centerlines: Mapping[str, PyCenterline],
    cut_slices: dict[tuple[str, int], int] | None = ...,
    max_hole_fraction: float = ...,
    max_ring_spacing_mm: float = ...,
) -> tuple[
    trimesh.Trimesh,
    trimesh.Trimesh,
    list[trimesh.Trimesh],
    dict[tuple[str, int], int],
    dict[tuple[str, int], str],
]: ...
def loose_pieces(mesh: trimesh.Trimesh) -> list[np.ndarray]: ...
def branch_path(
    centerline: PyCenterline, branch_id: int, start: _Point | np.ndarray
) -> np.ndarray: ...
def sweep_ring(ring: _Points, path: _Points) -> np.ndarray: ...
def stitch_rings(
    boundary_pts: _Points,
    iv_pts: Sequence[PyContourPoint] | _Points,
    outward_direction: np.ndarray | list[float] | None = ...,
    fillet_bulge: float = ...,
    fillet_layers: int = ...,
    fillet_weight: np.ndarray | list[float] | None = ...,
    fillet_direction: np.ndarray | list[float] | None = ...,
) -> trimesh.Trimesh: ...
def stitch_parts(
    iv_mesh: PyGeometry,
    mesh: trimesh.Trimesh,
    results: dict,
    n_points_iv_cont: int = ...,
    prox_start_mode: str = ...,
    dist_start_mode: str = ...,
    proximal_is_ostium: bool | None = ...,
    clamp_overshoot: float = ...,
    boundary_point_ratio: float = ...,
    fillet_bulge: float = ...,
    fillet_layers: int = ...,
    seam_points_a: int = ...,
    seam_points_b: int = ...,
    tree: PyDiscretizedVesselTree | None = ...,
    centerlines: Mapping[str, PyCenterline] | None = ...,
    branch_cut_slices: dict[tuple[str, int], int] | None = ...,
    proximal_cut_slice: int | None = ...,
    distal_cut_slice: int | None = ...,
) -> tuple[dict, dict[str, Any]]: ...
def stitch_cut_targets(
    iv_mesh: PyGeometry,
    results: dict,
    tree: PyDiscretizedVesselTree,
    proximal_is_ostium: bool | None = ...,
) -> dict[str, Any]: ...
def discretize_vessel(
    centerline: PyCenterline,
    vertices: list[tuple[float, float, float]],
    faces: list[list[int]],
    branch_id: int = ...,
    step_size: float = ...,
    n_points: int = ...,
    region_points: list[tuple[float, float, float]] | None = ...,
) -> list[PyContour]: ...

# (main_ref, clock_ref, counter_clock_ref), each an (x, y, z) tuple.
_RefTriplet = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]

class PyDiscretizedBranch:
    """One discretized branch of a coronary.

    Attributes
    ----------
    contours : list of PyContour
        Cross-sections along the branch, proximal → distal.
    parent : tuple of (int, int) or None
        Parent branch id (from the centerline) and the index of the parent
        contour nearest this branch's start. ``None`` for the main vessel.
    ostium : (main_ref, clock_ref, counter_clock_ref) or None
        Triplet on the first contour.  Its ``main_ref`` faces the vessel the branch
        leaves (aorta or parent branch).
    bifurcations : dict of int to (main_ref, clock_ref, counter_clock_ref)
        Triplet on this branch where each child branch leaves it, by child
        branch id.  Its ``main_ref`` is the child's start.

    A branch made by hand has no ostium and no bifurcations;
    :meth:`PyDiscretizedVesselTree.calculate_ref_pts` computes them.
    """

    contours: list[PyContour]
    def __init__(
        self, contours: list[PyContour], parent: tuple[int, int] | None = None
    ) -> None: ...
    @property
    def parent(self) -> tuple[int, int] | None: ...
    @property
    def ostium(self) -> _RefTriplet | None: ...
    @property
    def bifurcations(self) -> dict[int, _RefTriplet]: ...
    def __repr__(self) -> str: ...

class PyDiscretizedVesselTree:
    """Fully discretized coronary vessel tree.

    Attributes
    ----------
    discretized_aorta : list of PyContour
        Cross-sectional contours along the aorta.
    rca, lca : dict of int to PyDiscretizedBranch
        Branches by branch id, 0 being the main vessel. Ids are the
        centerline's branch ids.  A removed or failed branch is missing, the
        others keep their id. ``tree.rca[0].ostium`` is the RCA ostium triplet,
        ``tree.lca[0].bifurcations[1]`` the triplet where LCA branch 1 leaves
        the main vessel. The branch objects are shared, so editing
        ``tree.rca[k].contours`` edits the tree.
    ao_rca : tuple[float, float, float]
        Centroid ``(x, y, z)`` of the aorta slice closest to the RCA ostium.
    ao_lca : tuple[float, float, float]
        Centroid ``(x, y, z)`` of the aorta slice closest to the LCA ostium.
    spacing : float
        Arc length between cross-sections in mm.

    Usually made by :func:`discretize_vessel_tree`.
    """

    discretized_aorta: list[PyContour]
    rca: dict[int, PyDiscretizedBranch]
    lca: dict[int, PyDiscretizedBranch]
    ao_rca: tuple[float, float, float]
    ao_lca: tuple[float, float, float]
    def __init__(
        self,
        rca: dict[int, PyDiscretizedBranch],
        lca: dict[int, PyDiscretizedBranch],
        discretized_aorta: list[PyContour] = ...,
        ao_rca: tuple[float, float, float] = ...,
        ao_lca: tuple[float, float, float] = ...,
        spacing: float = ...,
    ) -> None: ...
    @property
    def spacing(self) -> float: ...
    def __repr__(self) -> str: ...
    def calculate_ref_pts(self) -> None: ...

def discretize_vessel_tree(
    ao_cl: PyCenterline,
    rca_cl: PyCenterline,
    lca_cl: PyCenterline,
    results: dict,
    step_size: float = ...,
    n_points: int = ...,
) -> PyDiscretizedVesselTree: ...
