"""Reconnect side branches that leave the replaced segment to the intravascular wall.

When the anomalous segment is cut out of the CCTA mesh, a side branch leaving
it loses its junction: it stays in the mesh as a loose piece (see
:func:`~multimodars.label_anomalous_region`, which leaves such branches in
``"off_path_points"``).  :func:`reconnect_side_branches` joins every such piece
to the intravascular wall that replaces the segment:

1. The CCTA piece is cut at the plane of one of the branch's contours in the
   discretized tree, and everything between that plane and the parent vessel
   is removed.  The cut leaves a clean, planar rim.  Unless a contour is
   chosen, the first one from the parent outwards that joins the branch is
   taken: next to the parent the plane usually still crosses the junction.
2. That rim is carried back along the branch centerline to the branch's
   first point, one layer per centerline point, each turned to lie across
   the centerline there.  Where each rim point, followed from layer to
   layer, first crosses the intravascular wall gives the hole, and the wall
   inside it is removed.  A branch wider than the intravascular vessel is
   narrowed to at most *max_hole_fraction* of its circumference, and a hole
   running past an end of the intravascular segment is moved in, clear of
   the two rings at that end.  The hole's rim is snapped onto that outline,
   since the intravascular grid is coarse along the vessel (one ring per
   frame).
3. The cut rim is bridged to the hole through the layers short of the wall:
   a strip between each two consecutive layers, then one from the last layer
   to the hole's rim.  All come from the same contour and so have about the
   same shape, and the bridge follows the branch even where it bends.

The tree must match the mesh: after scaling the mesh, move it along with
:func:`~multimodars.ccta.scaling.sync_tree_to_mesh`.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree

from ...multimodars import cut_mesh_at_contour as _cut_mesh_at_contour
from .boundary import _densify_boundary, clean_open_boundary

if TYPE_CHECKING:
    from ...multimodars import (
        PyCenterline,
        PyContour,
        PyDiscretizedVesselTree,
        PyFrame,
    )

_VESSELS = ("rca", "lca")
_OVERLAPS = "its hole would overlap or touch the hole of "
_MIN_PIECE_VERTICES = 20
# A hole running past an end of the intravascular segment is squeezed to fit,
# down to this share of the length of the part on that side of its middle.
_MIN_END_SQUEEZE = 0.5
# Distance in mm a squeezed hole keeps from the rings it may not reach.
_END_CLEARANCE = 1e-3
# Rings further from an end a moved-in hole is tried at when cleaning its rim
# reaches the end ring.
#: Rim vertices of a hole sharper than this (cosine of the corner, 0.5 is 60 degrees)
#: are cut away.  The rim is laid on the outline afterwards, so blunter corners
#: need no cleaning, and cleaning them eats the wall up to the next hole or
#: the end of the segment.
_RIM_SPIKE_COS = 0.5
_RIM_INTO_END = "cleaning its rim would cut into the end of the intravascular segment"
# Contours tried for a side branch without a chosen cut slice.
_MAX_AUTO_CONTOURS = 20


def reconnect_side_branches(
    ccta_mesh: trimesh.Trimesh,
    iv_mesh: trimesh.Trimesh,
    iv_frames: list[PyFrame],
    results: dict,
    tree: PyDiscretizedVesselTree,
    centerlines: Mapping[str, PyCenterline],
    cut_slices: dict[tuple[str, int], int] | None = None,
    max_hole_fraction: float = 0.5,
    max_ring_spacing_mm: float = 0.25,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh, list[trimesh.Trimesh]]:
    """Join loose CCTA side branches to the intravascular wall.

    Parameters
    ----------
    ccta_mesh : trimesh.Trimesh
        CCTA mesh with the segment removed.  A connected piece other than the
        largest, most of whose vertices are ``"off_path_points"``, is a side
        branch cut off by the removal.  Other pieces (e.g. the distal vessel,
        which the stitch joins) are left alone.
    iv_mesh : trimesh.Trimesh
        Intravascular lumen surface, one ring of vertices per frame (as built
        by ``geometry_to_trimesh`` from *iv_frames*).
    iv_frames : list of PyFrame
        The frames *iv_mesh* was built from, proximal to distal.
    results : dict
        Labelled results with the per-branch labels (``"rca_branches"`` /
        ``"lca_branches"``), naming the branch of each piece.
    tree : PyDiscretizedVesselTree
        Discretized tree of the mesh before the removal, synced to any scaling
        since.  A contour of each branch gives the cut plane.
    centerlines : mapping of str to PyCenterline
        Whole centerline of each vessel (``"rca"`` / ``"lca"``), the one
        *tree* was discretized with.  The cut rim is carried back along its
        branch's centerline, a layer at each point to the branch's first
        point (on the parent vessel), and the bridge runs through the layers.
    cut_slices : dict of (str, int) to int, optional
        Contour index each branch is cut at, by ``(vessel, branch_id)``
        (e.g. ``{("rca", 3): 2}``).  If that cut fails (the plane crosses the
        rim left by the removal, or a junction) or the cut rim reaches into
        the intravascular lumen, the branch is left loose with a warning
        naming the key to set; no other contour is tried.  For a branch not
        listed, its contours are tried from the first on (up to 20) and the
        first that joins the branch is taken; one that would cut off a branch
        growing out of it ends the search.
    max_hole_fraction : float, optional
        Largest share of the intravascular circumference a hole may span
        (default 0.5); a wider footprint is narrowed towards the branch side.
    max_ring_spacing_mm : float, optional
        The intravascular frames are often a millimetre or more apart, so a
        hole would cover a single ring.  Before cutting, rings are interpolated
        between the frames until they are at most this far apart (default
        0.25).  The surface stays the same and the end rings stay where they
        are, so the proximal and distal patches still join it.

    Returns
    -------
    (trimesh.Trimesh, trimesh.Trimesh, list of trimesh.Trimesh)
        The CCTA mesh with the pieces cut at their chosen contours, the
        intravascular mesh with the holes (densified, their rim vertices moved
        onto the imprints; *iv_mesh* itself when nothing is reconnected), and
        the bridging strips.  Vertices
        are shared by coordinate, so the parts join on ``merge_vertices``.
        A piece that cannot be reconnected is left as it is, with a warning.

    Notes
    -----
    Two branches leaving side by side can share a stub and so one loose
    piece; each is cut and joined on its own, and the piece is reconnected
    only if all of them can be.  Two of them whose holes would overlap (a
    double branch on one trunk) are joined through one hole instead: each is
    carried towards the wall until the two meet, there they run into one
    trunk ring around both, and the trunk is joined to the wall like a
    single branch.  Otherwise a branch is refused (with a warning naming
    the other branch) if its hole would overlap or touch another's (two rims
    keep at least one wall vertex between them), or if its bridge would cut
    through another branch or its bridge.

    A hole keeps clear of the two rings at each end of the intravascular
    segment (the end ring joins the stitch's patch, the next becomes the
    hole's rim).  A footprint running past them is moved in: ring points that
    missed the wall are brought to the furthest that met it, and the rest of
    that side is squeezed towards the footprint's middle, down to half its
    length.  A branch needing more than that is left loose.
    """
    out = reconnect_side_branches_report(
        ccta_mesh,
        iv_mesh,
        iv_frames,
        results,
        tree,
        centerlines,
        cut_slices=cut_slices,
        max_hole_fraction=max_hole_fraction,
        max_ring_spacing_mm=max_ring_spacing_mm,
    )
    return out.ccta_mesh, out.iv_mesh, out.bridges


@dataclass
class Reconnection:
    """What :func:`reconnect_side_branches_report` did."""

    #: The CCTA mesh with the joined pieces cut at their contours.
    ccta_mesh: trimesh.Trimesh
    #: The intravascular mesh with the holes.
    iv_mesh: trimesh.Trimesh
    #: The strips bridging each branch to its hole.
    bridges: list[trimesh.Trimesh]
    #: Contour each joined branch was cut at, by ``(vessel, branch_id)``.
    cut_slices: dict[tuple[str, int], int] = field(default_factory=dict)
    #: Why each branch was left loose, by ``(vessel, branch_id)``.
    not_reconnected: dict[tuple[str, int], str] = field(default_factory=dict)


def side_branch_targets(
    ccta_mesh: trimesh.Trimesh, results: dict, tree: PyDiscretizedVesselTree
) -> list[tuple[str, int]]:
    """``(vessel, branch_id)`` of every side branch the stitch would try to
    reconnect (the branches the loose ``"off_path_points"`` pieces of
    *ccta_mesh* start with), the keys of *cut_slices*."""
    return [
        key
        for piece in _off_path_pieces(ccta_mesh, results)
        for key in _root_branches(ccta_mesh.vertices[piece], results, tree)
    ]


def reconnect_side_branches_report(
    ccta_mesh: trimesh.Trimesh,
    iv_mesh: trimesh.Trimesh,
    iv_frames: list[PyFrame],
    results: dict,
    tree: PyDiscretizedVesselTree,
    centerlines: Mapping[str, PyCenterline],
    cut_slices: dict[tuple[str, int], int] | None = None,
    max_hole_fraction: float = 0.5,
    max_ring_spacing_mm: float = 0.25,
) -> Reconnection:
    """:func:`reconnect_side_branches`, also saying which contour each branch
    was cut at and why the others were left loose."""
    rings = _densify_rings(
        np.array([f.lumen.points_as_tuples() for f in iv_frames], dtype=np.float64),
        max_ring_spacing_mm,
    )
    lumen = _Lumen(rings)
    n_per_frame = rings.shape[1]
    ccta_faces = np.asarray(ccta_mesh.faces).copy()
    iv_vertices = rings.reshape(-1, 3).copy()
    iv_faces = _tube_faces(rings)
    ctx = _Context(
        lumen=lumen,
        # The wall before any hole, for the imprints.
        wall=trimesh.Trimesh(iv_vertices.copy(), iv_faces, process=False),
        results=results,
        tree=tree,
        centerlines=centerlines,
        cut_slices=dict(cut_slices or {}),
        max_hole_fraction=max_hole_fraction,
    )
    state = _WallState(
        iv_vertices,
        iv_faces,
        np.full(len(iv_vertices), -1),
        np.arange(len(iv_vertices)) // n_per_frame,
    )
    joined: list[_Joined] = []
    not_reconnected: dict[tuple[str, int], str] = {}

    for piece in _off_path_pieces(ccta_mesh, results):
        roots = _root_branches(ccta_mesh.vertices[piece], results, tree)
        if not roots:
            warnings.warn(
                f"a loose CCTA piece of {len(piece)} vertices belongs to no labelled "
                "side branch, left as it is",
                UserWarning,
                stacklevel=2,
            )
            continue
        # Every branch the piece starts with is reconnected, or none: cutting
        # one drops the stub the others hang off.
        out = _join_piece(
            ctx, state, ccta_mesh.vertices, ccta_faces, piece, roots, joined
        )
        if isinstance(out[0], str):
            reason, (vessel, branch_id) = out
            name = f"{vessel.upper()} branch {branch_id}"
            siblings = [f"{v.upper()} branch {b}" for v, b in roots if b != branch_id]
            also = (
                f" (nor {', '.join(siblings)}, which leave the same loose piece)"
                if siblings
                else ""
            )
            warnings.warn(
                f"{name}: {reason}, not reconnected{also}",
                UserWarning,
                stacklevel=2,
            )
            not_reconnected[(vessel, branch_id)] = reason
            for key in roots:
                not_reconnected.setdefault(
                    key,
                    f"leaves the same loose piece as {name}, which was not reconnected",
                )
            continue
        state, done = out
        ccta_faces = ccta_faces[~np.isin(ccta_faces[:, 0], piece)]
        joined += done
        for j in done:
            print(
                f"Reconnected {j.name}: cut at contour {j.slice_idx}, rims of "
                f"{j.n_ring} and {j.n_rim} points"
            )

    if not joined:
        return Reconnection(ccta_mesh, iv_mesh, [], {}, not_reconnected)
    ccta_out = cast(
        trimesh.Trimesh,
        trimesh.util.concatenate(
            [_with_faces(ccta_mesh.vertices, ccta_faces), *(j.piece for j in joined)]
        ),
    )
    return Reconnection(
        ccta_out,
        _with_faces(state.vertices, state.faces),
        [j.bridge for j in joined],
        {j.key: j.slice_idx for j in joined},
        not_reconnected,
    )


def _join_piece(
    ctx: _Context,
    state: _WallState,
    vertices: np.ndarray,
    faces: np.ndarray,
    piece: np.ndarray,
    roots: list[tuple[str, int]],
    joined: list[_Joined],
):
    """Join every branch *piece* starts with.  Returns the new wall state and
    the joined branches, or why one could not be joined and which.

    Two branches whose holes overlap (a double branch on one trunk) are
    tried again as a pair, see :func:`_join_pair`."""
    pair: tuple[_Joined, tuple[str, int]] | None = None
    while True:
        trial = state.copy()
        done: list[_Joined] = []
        again = False
        for vessel, branch_id in roots:
            if pair is not None and (vessel, branch_id) == pair[1]:
                continue
            others = [*joined, *done]
            if pair is not None and (vessel, branch_id) == pair[0].key:
                both = _join_pair(
                    ctx, trial, vertices, faces, piece, pair[0], *pair[1], others
                )
                if isinstance(both, str):
                    mate = f"{pair[1][0].upper()} branch {pair[1][1]}"
                    reason = (
                        f"its hole would overlap that of {mate}, which leaves the "
                        "same loose piece, and the two could not be joined on a "
                        f"common trunk ({both})"
                    )
                    return reason, (vessel, branch_id)
                done += both
                continue
            out = _join_branch(
                ctx, trial, vertices, faces, piece, vessel, branch_id, others
            )
            if isinstance(out, str):
                first = _overlapped(out, done) if pair is None else None
                if first is None:
                    return out, (vessel, branch_id)
                pair = (first, (vessel, branch_id))
                again = True
                break
            done.append(out)
        if not again:
            return trial, done


@dataclass
class _Context:
    """What every branch of :func:`reconnect_side_branches` is joined with."""

    lumen: _Lumen
    wall: trimesh.Trimesh
    results: dict
    tree: PyDiscretizedVesselTree
    centerlines: Mapping[str, PyCenterline]
    cut_slices: dict[tuple[str, int], int]
    max_hole_fraction: float


@dataclass
class _WallState:
    """The intravascular wall as holes are cut into it.  ``owner`` gives, per
    vertex, the index in ``names`` of the branch whose hole (or the band of
    vertices around its rim) it belongs to, -1 for none.  ``frame`` gives the
    (densified) frame each vertex lies on, also for vertices added to a rim."""

    vertices: np.ndarray
    faces: np.ndarray
    owner: np.ndarray
    frame: np.ndarray
    names: list[str] = field(default_factory=list)

    def copy(self) -> _WallState:
        return _WallState(
            self.vertices.copy(),
            self.faces,
            self.owner.copy(),
            self.frame.copy(),
            list(self.names),
        )


@dataclass
class _Joined:
    """A side branch joined to the wall."""

    name: str
    key: tuple[str, int]
    slice_idx: int
    #: The branch, cut at its contour and left open there.
    piece: trimesh.Trimesh
    bridge: trimesh.Trimesh
    n_ring: int
    n_rim: int


def _join_branch(
    ctx: _Context,
    state: _WallState,
    vertices: np.ndarray,
    faces: np.ndarray,
    piece: np.ndarray,
    vessel: str,
    branch_id: int,
    others: list[_Joined],
) -> _Joined | str:
    """Cut one branch of *piece*, cut its hole into *state* and bridge the two,
    or say why not (*state* is then left as it was).

    The branch is cut at the contour chosen in ``cut_slices``.  Without a
    choice the contours are tried from the parent outwards and the first that
    joins the branch without cutting off a branch growing out of it is taken
    (up to ``_MAX_AUTO_CONTOURS``)."""
    lumen = ctx.lumen
    nodes = getattr(ctx.tree, vessel)
    contours = list(nodes[branch_id].contours)
    if not contours:
        return "it has no contours in the discretized tree"
    origin = float(lumen.position(np.array([contours[0].centroid]))[0])
    if not 0.0 <= origin <= lumen.arclength[-1]:
        gap, where = (
            (-origin, "before")
            if origin < 0.0
            else (origin - lumen.arclength[-1], "after")
        )
        return (
            f"it leaves its parent {gap:.1f} mm {where} the intravascular segment, "
            "where there is no intravascular wall to join it to"
        )

    chosen = ctx.cut_slices.get((vessel, branch_id))
    if chosen is not None and not 0 <= chosen < len(contours):
        return f"cut slice {chosen} out of range ({len(contours)} contours)"
    candidates = (
        list(range(min(len(contours), _MAX_AUTO_CONTOURS)))
        if chosen is None
        else [chosen]
    )
    reasons: dict[int, str] = {}
    for slice_idx in candidates:
        trial = state.copy()
        out = _join_branch_at(
            ctx, trial, vertices, faces, piece, vessel, branch_id, slice_idx, others
        )
        if not isinstance(out, str):
            lost = _branches_cut_off(ctx, vertices[piece], out.piece, vessel, branch_id)
            if lost and chosen is not None:
                names = ", ".join(str(k) for k in lost)
                print(
                    f"Warning: the cut of {vessel.upper()} branch {branch_id} at "
                    f"contour {chosen} also cuts off {vessel.upper()} branch {names}, "
                    "which leaves it before the cut and is not in the stitched mesh"
                )
            elif lost:
                # So would every contour further out.
                return (
                    f"none of its contours 0 to {slice_idx - 1} could be joined, and "
                    f"a cut from contour {slice_idx} on would cut off "
                    f"{vessel.upper()} branch {lost[0]}, which leaves it before; "
                    f"choose a plane with cut_slices[({vessel!r}, {branch_id})]"
                )
        if not isinstance(out, str):
            state.__dict__.update(trial.__dict__)
            return out
        reasons[slice_idx] = out
    if chosen is not None:
        return reasons[chosen]
    # The reason of the first contour that could be cut says most: next to
    # the parent the plane still crosses the junction.
    cut_ok = [k for k, why in reasons.items() if not why.startswith("cutting at")]
    k = cut_ok[0] if cut_ok else candidates[-1]
    return (
        f"none of its contours 0 to {candidates[-1]} could be joined "
        f"(contour {k}: {reasons[k]})"
    )


def _branches_cut_off(
    ctx: _Context,
    piece_coords: np.ndarray,
    cut_piece: trimesh.Trimesh,
    vessel: str,
    branch_id: int,
) -> list[int]:
    """Branches growing out of *branch_id* that the loose piece holds and the
    cut piece has lost (``_MIN_PIECE_VERTICES`` of their vertices or more):
    they leave the branch before the cut."""
    nodes = getattr(ctx.tree, vessel)
    below = {branch_id}
    grown = True
    while grown:
        grown = False
        for k, node in nodes.items():
            if k not in below and node.parent is not None and node.parent[0] in below:
                below.add(k)
                grown = True
    below.discard(branch_id)
    if not below:
        return []
    before = set(map(tuple, piece_coords))
    after = set(map(tuple, cut_piece.vertices))
    labels = ctx.results.get(f"{vessel}_branches", {})
    return [
        k
        for k in sorted(below)
        if len(before.intersection(map(tuple, labels.get(k, []))) - after)
        >= _MIN_PIECE_VERTICES
    ]


def _join_branch_at(
    ctx: _Context,
    state: _WallState,
    vertices: np.ndarray,
    faces: np.ndarray,
    piece: np.ndarray,
    vessel: str,
    branch_id: int,
    slice_idx: int,
    others: list[_Joined],
) -> _Joined | str:
    """:func:`_join_branch` at contour *slice_idx* (on failure *state* may be
    partly changed)."""
    lumen = ctx.lumen
    name = f"{vessel.upper()} branch {branch_id}"
    hint = f"choose another plane with cut_slices[({vessel!r}, {branch_id})]"
    contours = list(getattr(ctx.tree, vessel)[branch_id].contours)

    cut_piece = _cut_branch(vertices, faces, piece, contours[slice_idx])
    if isinstance(cut_piece, str):
        return f"cutting at contour {slice_idx} failed ({cut_piece}), {hint}"
    piece_mesh, branch_pts = cut_piece
    if (lumen.outside_by(branch_pts) < 0.0).any():
        return f"contour {slice_idx} reaches into the intravascular lumen, {hint}"

    path = _branch_path(
        ctx.centerlines[vessel], branch_id, np.asarray(contours[slice_idx].centroid)
    )
    made = _hole_for_ring(ctx, state, name, hint, branch_pts, path)
    if isinstance(made, str):
        return made
    bridge, notes, hole = made
    for other in others:
        if (
            _meshes_cross(bridge, other.bridge)
            or _meshes_cross(bridge, other.piece)
            or _meshes_cross(piece_mesh, other.bridge)
        ):
            return (
                f"its bridge to the wall would cross {other.name} or its bridge; "
                f"{hint} nearer the parent vessel, or of {other.name}"
            )

    # Only now: a contour that is not taken says nothing.
    for note in notes:
        print(note)
    n_rim = hole.commit(state, name)
    return _Joined(
        name, (vessel, branch_id), slice_idx, piece_mesh, bridge, len(branch_pts), n_rim
    )


@dataclass
class _Hole:
    """A hole cut for a ring, not yet part of the wall state."""

    faces: np.ndarray
    removed: np.ndarray
    rim: np.ndarray
    rim_pts: np.ndarray

    def commit(self, state: _WallState, name: str) -> int:
        """Make the hole part of *state* as *name*'s.  Returns its rim size."""
        index = len(state.names)
        state.names.append(name)
        state.faces = self.faces
        state.vertices[self.rim] = self.rim_pts
        # The hole, its rim and the vertices next to the rim are this branch's.
        band = np.unique(self.faces[np.isin(self.faces, self.rim).any(axis=1)])
        state.owner[self.removed] = index
        state.owner[band] = index
        return len(self.rim)


def _hole_for_ring(
    ctx: _Context,
    state: _WallState,
    name: str,
    hint: str,
    ring: np.ndarray,
    path: np.ndarray,
) -> tuple[trimesh.Trimesh, list[str], _Hole] | str:
    """The bridge from *ring* to the wall along *path* (which starts at the
    ring's centre), what to say about it and the hole it ends in, or why not.
    *state* is not changed but for vertices added to a rim."""
    lumen = ctx.lumen
    # The cut rim, carried back along the branch centerline to its first
    # point (one layer per centerline point, each turned to face along the
    # centerline), leaves its imprint on the wall where each point first
    # meets it.  The layers short of the wall become the bridge's rings.
    layers = _sweep_ring(ring, path)
    imprint, hit, reach = _imprint(layers, ctx.wall)
    layers = _layers_short_of_wall(layers, reach)
    notes = []
    if not hit.all():
        notes.append(
            f"{name}: {np.count_nonzero(~hit)} of {len(hit)} ring points "
            "miss the intravascular wall (branch wider than the vessel)"
        )
    footprint = _Footprint(
        lumen, imprint, ring.mean(axis=0), ctx.max_hole_fraction, hit
    )
    if footprint.overrun is not None:
        end, past = footprint.overrun
        return (
            f"its footprint runs {past:.1f} mm past the {end} end of the "
            f"intravascular segment, too far to move the hole in; {hint} (a "
            "contour further out often leaves a shorter footprint)"
        )
    cut = _cut_footprint(state, footprint)
    if isinstance(cut, str):
        return cut
    if footprint.narrowed < 1.0:
        notes.append(
            f"{name}: narrowed the hole to {footprint.narrowed:.0%} of its width "
            f"({ctx.max_hole_fraction:.0%} of the intravascular circumference)"
        )
    for end, mm in footprint.moved_in.items():
        notes.append(
            f"{name}: its footprint ran {mm:.1f} mm past the {end} end of the "
            "intravascular segment, moved that end of the hole in"
        )
    new_faces, hole, rim = cut
    if len(rim) < len(footprint.outline):
        # A small branch on a coarse wall: one rim vertex per ring point.
        new_faces, rim = _densify_rim(state, new_faces, rim, len(footprint.outline))
    # Each ring point's imprint becomes a rim vertex (where narrowing or
    # shortening moved the outline, the outline's point does).
    anchors = footprint.to_wall(footprint.outline)
    exact = hit & footprint.kept
    anchors[exact] = imprint[exact]
    laid = footprint.anchor(state.vertices[rim], state.frame[rim], anchors)
    if isinstance(laid, str):
        return laid
    order, rim_pts, at = laid
    bridge = _layered_bridge(layers, rim_pts, at)
    return bridge, notes, _Hole(new_faces, hole, rim[order], rim_pts)


def _overlapped(reason: str, done: list[_Joined]) -> _Joined | None:
    """The branch of *done* whose hole *reason* says is in the way."""
    at = reason.find(_OVERLAPS)
    if at < 0:
        return None
    name = reason[at + len(_OVERLAPS) :].rstrip(")")
    return next((j for j in done if j.name == name), None)


def _join_pair(
    ctx: _Context,
    state: _WallState,
    vertices: np.ndarray,
    faces: np.ndarray,
    piece: np.ndarray,
    first: _Joined,
    vessel: str,
    branch_id: int,
    others: list[_Joined],
) -> list[_Joined] | str:
    """Join *first* and branch *branch_id*, which leave the same loose piece
    and whose holes overlap, through one hole (*state* has neither's yet), or
    say why not.

    Each is cut at its own contour (*first* where it was cut before) and
    carried towards the wall until the two meet.  There they run into one
    trunk ring around both, and the trunk is joined to the wall like a single
    branch."""
    contours = list(getattr(ctx.tree, vessel)[branch_id].contours)
    chosen = ctx.cut_slices.get((vessel, branch_id))
    candidates = (
        list(range(min(len(contours), _MAX_AUTO_CONTOURS)))
        if chosen is None
        else [chosen]
    )
    reasons: dict[int, str] = {}
    for slice_idx in candidates:
        trial = state.copy()
        out = _join_pair_at(
            ctx,
            trial,
            vertices,
            faces,
            piece,
            first,
            vessel,
            branch_id,
            slice_idx,
            others,
        )
        if not isinstance(out, str):
            state.__dict__.update(trial.__dict__)
            return out
        reasons[slice_idx] = out
    cut_ok = [k for k, why in reasons.items() if not why.startswith("cutting")]
    k = cut_ok[0] if cut_ok else candidates[-1]
    return f"contour {k}: {reasons[k]}" if chosen is None else reasons[k]


def _join_pair_at(
    ctx: _Context,
    state: _WallState,
    vertices: np.ndarray,
    faces: np.ndarray,
    piece: np.ndarray,
    first: _Joined,
    vessel: str,
    branch_id: int,
    slice_idx: int,
    others: list[_Joined],
) -> list[_Joined] | str:
    """:func:`_join_pair` with the second branch cut at contour *slice_idx*."""
    lumen = ctx.lumen
    second = f"{vessel.upper()} branch {branch_id}"
    name = f"{first.name} and {second}"
    hint = "choose other planes with cut_slices"
    pieces, tubes, paths = [], [], []
    for (v, b), k in ((first.key, first.slice_idx), ((vessel, branch_id), slice_idx)):
        contour = list(getattr(ctx.tree, v)[b].contours)[k]
        cut = _cut_branch(vertices, faces, piece, contour)
        if isinstance(cut, str):
            return f"cutting {v.upper()} branch {b} at contour {k} failed ({cut})"
        piece_mesh, ring = cut
        if (lumen.outside_by(ring) < 0.0).any():
            return (
                f"contour {k} of {v.upper()} branch {b} reaches into the "
                "intravascular lumen"
            )
        path = _branch_path(ctx.centerlines[v], b, np.asarray(contour.centroid))
        layers = _sweep_ring(ring, path)
        tubes.append(_layers_short_of_wall(layers, _imprint(layers, ctx.wall)[2]))
        pieces.append(piece_mesh)
        paths.append(path)

    trunk = _trunk(lumen, tubes, paths)
    if isinstance(trunk, str):
        return trunk
    made = _hole_for_ring(ctx, state, name, hint, trunk.ring, trunk.path)
    if isinstance(made, str):
        return made
    to_wall, notes, hole = made
    bridges = [
        cast(
            trimesh.Trimesh,
            trimesh.util.concatenate([*_ring_strips(tube), pants, *extra]),
        )
        for tube, pants, extra in zip(trunk.tubes, trunk.pants, ([to_wall], []))
    ]
    for other in others:
        if any(
            _meshes_cross(bridge, other.bridge) or _meshes_cross(bridge, other.piece)
            for bridge in bridges
        ) or any(_meshes_cross(part, other.bridge) for part in pieces):
            return f"the common trunk would cross {other.name} or its bridge; {hint}"

    for note in notes:
        print(note)
    print(
        f"{name} leave the wall through one hole: joined on a common trunk "
        f"of {len(trunk.ring)} points"
    )
    n_rim = hole.commit(state, name)
    return [
        _Joined(
            first.name,
            first.key,
            first.slice_idx,
            pieces[0],
            bridges[0],
            trunk.tubes[0].shape[1],
            n_rim,
        ),
        _Joined(
            second,
            (vessel, branch_id),
            slice_idx,
            pieces[1],
            bridges[1],
            trunk.tubes[1].shape[1],
            n_rim,
        ),
    ]


@dataclass
class _Trunk:
    """Where two branches run into one, see :func:`_trunk`."""

    #: Each branch's rings, from its cut to where the two meet.
    tubes: list[np.ndarray]
    #: Each branch's strip from its last ring to its half of the trunk ring.
    pants: list[trimesh.Trimesh]
    #: The ring around both, and the way from its centre to the wall.
    ring: np.ndarray
    path: np.ndarray


def _ring_strips(layers: np.ndarray) -> list[trimesh.Trimesh]:
    """The tube through *layers*, point ``j`` joined to point ``j`` (nothing
    for a single layer)."""
    k, n = layers.shape[:2]
    if k < 2:
        return []
    one = np.asarray(_anchored_bridge(layers[0], layers[0], np.arange(n)).faces)
    return [
        trimesh.Trimesh(
            vertices=layers.reshape(-1, 3),
            faces=np.vstack([one + i * n for i in range(k - 1)]),
            process=False,
        )
    ]


def _path_ahead(path: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """The centre of *ring*, then the points of *path* after the one nearest it."""
    centre = ring.mean(axis=0)
    i = int(np.argmin(np.linalg.norm(path - centre, axis=1)))
    return np.vstack([centre[None], path[i + 1 :]])


def _resampled(line: np.ndarray, n: int) -> np.ndarray:
    """*n* points evenly along the polyline *line*, ends included."""
    s = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    )
    q = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(q, s, line[:, i]) for i in range(line.shape[1])])


def _trunk(
    lumen: _Lumen, tubes: list[np.ndarray], paths: list[np.ndarray]
) -> _Trunk | str:
    """Run the two *tubes* (each a branch's rings on its way to the wall along
    its *path*) into one trunk ring.

    The tubes are shortened from the wall's side until they do not cross and
    the trunk ring, a step ahead of their last rings, lies outside the lumen.
    """
    tubes = list(tubes)
    while True:
        strips = [_ring_strips(t) for t in tubes]
        crossing = bool(
            strips[0] and strips[1] and _meshes_cross(strips[0][0], strips[1][0])
        )
        made = None if crossing else _trunk_ring(tubes, paths)
        if isinstance(made, str):
            return made
        if made is not None and (lumen.outside_by(made.ring) > 0.0).all():
            return made
        if max(len(t) for t in tubes) < 2:
            return (
                "the two branches meet inside the intravascular lumen; choose "
                "contours further out with cut_slices"
            )
        tubes = [t[:-1] if len(t) > 1 else t for t in tubes]


def _trunk_ring(tubes: list[np.ndarray], paths: list[np.ndarray]) -> _Trunk | str:
    """The trunk ring a step ahead of the last rings of the two *tubes*: the
    hull around both, seen along their common direction.  A seam across it,
    between the two, closes each half into a loop for that branch's strip."""
    ends = [t[-1] for t in tubes]
    ahead = [_path_ahead(p, e) for p, e in zip(paths, ends)]
    if min(len(a) for a in ahead) < 2:
        return "a branch has no centerline left towards the wall"
    heading = [a[1] - a[0] for a in ahead]
    t = sum(h / max(np.linalg.norm(h), 1e-12) for h in heading)
    if np.linalg.norm(t) < 1e-6:
        return "the two branches run against each other"
    t = t / np.linalg.norm(t)
    e1 = np.cross(t, [1.0, 0.0, 0.0] if abs(t[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(t, e1)
    centres = [e.mean(axis=0) for e in ends]
    origin = 0.5 * (centres[0] + centres[1])

    def flat(points: np.ndarray) -> np.ndarray:
        rel = points - origin
        return np.column_stack([rel @ e1, rel @ e2])

    flats = [flat(e) for e in ends]
    both = np.vstack(flats)
    try:
        hull = both[ConvexHull(both).vertices]  # anticlockwise
    except QhullError:
        return "the two cut rings do not span a trunk"
    mids = [f.mean(axis=0) for f in flats]
    across = mids[1] - mids[0]
    if np.linalg.norm(across) < 1e-6:
        return "the two branches lie on top of each other"
    across = across / np.linalg.norm(across)
    middle = 0.5 * (mids[0] + mids[1])
    # Where the line between the two leaves the hull.
    side = (hull - middle) @ across
    ends_at = [
        i
        for i in range(len(hull))
        if (side[i] < 0.0) != (side[(i + 1) % len(hull)] < 0.0)
    ]
    if len(ends_at) != 2:
        return "the two cut rings do not span a trunk"

    def crossing(i: int) -> np.ndarray:
        a, b = hull[i], hull[(i + 1) % len(hull)]
        f = side[i] / (side[i] - side[(i + 1) % len(hull)])
        return a + f * (b - a)

    def arc(i: int, j: int) -> np.ndarray:
        """Along the hull from its crossing after vertex i to the one after j."""
        k, between = (i + 1) % len(hull), []
        while True:
            between.append(hull[k])
            if k == j:
                break
            k = (k + 1) % len(hull)
        return np.vstack(
            [crossing(i)[None], *[b[None] for b in between], crossing(j)[None]]
        )

    i, j = ends_at
    arcs = [arc(i, j), arc(j, i)]
    if ((arcs[0] - middle) @ across).mean() > 0.0:
        arcs = arcs[::-1]
    counts = [e.shape[0] for e in ends]
    halves = [_resampled(a, n + 1)[:-1] for a, n in zip(arcs, counts)]
    ring_flat = np.vstack(halves)
    spacing = float(
        np.linalg.norm(
            np.diff(np.vstack([ring_flat, ring_flat[:1]]), axis=0), axis=1
        ).mean()
    )
    p, q = halves[0][0], halves[1][0]
    n_seam = max(1, round(float(np.linalg.norm(q - p)) / max(spacing, 1e-9)) - 1)
    along = np.arange(1, n_seam + 1) / (n_seam + 1)
    seam_flat = p + along[:, None] * (q - p)

    radius = float(
        np.mean([np.linalg.norm(f - m, axis=1).mean() for f, m in zip(flats, mids)])
    )
    step = 0.5 * radius
    front = max(float(((e - origin) @ t).max()) for e in ends)
    base = origin + (front + step) * t

    def lifted(points: np.ndarray, back: np.ndarray | float = 0.0) -> np.ndarray:
        return (
            base
            + points[:, :1] * e1
            + points[:, 1:] * e2
            - np.reshape(back, (-1, 1)) * t
        )

    ring = lifted(ring_flat)
    # The seam rises towards the branches: their carina.
    seam = lifted(seam_flat, step * np.sin(np.pi * along))
    n0 = counts[0]
    loops = [
        np.vstack([ring[:n0], ring[n0 : n0 + 1], seam[::-1]]),
        np.vstack([ring[n0:], ring[:1], seam]),
    ]
    pants = [_strip_to_loop(e, loop, flat) for e, loop in zip(ends, loops)]

    centre = ring.mean(axis=0)
    way = 0.5 * (_resampled(ahead[0], 12) + _resampled(ahead[1], 12))
    way = way[(way - centre) @ t > 0.5 * step]
    if len(way) == 0:
        return "the common trunk has no way left to the wall"
    return _Trunk(tubes, pants, ring, np.vstack([centre[None], way]))


def _strip_to_loop(ring: np.ndarray, loop: np.ndarray, flat) -> trimesh.Trimesh:
    """Strip from *ring* to the closed *loop* ahead of it, both seen in the
    plane *flat* maps to: the loop is taken the way the ring runs, from the
    point nearest the ring's first, and the two are paired by their share of
    the way round."""
    ring_flat, loop_flat = flat(ring), flat(loop)
    if np.sign(_area_2d(ring_flat)) != np.sign(_area_2d(loop_flat)):
        loop, loop_flat = loop[::-1], loop_flat[::-1]
    start = int(np.argmin(np.linalg.norm(loop_flat - ring_flat[0], axis=1)))
    loop = np.roll(loop, -start, axis=0)
    steps = np.linalg.norm(np.diff(np.vstack([ring, ring[:1]]), axis=0), axis=1)
    share = np.concatenate([[0.0], np.cumsum(steps)[:-1]]) / steps.sum()
    at = np.minimum((share * len(loop)).astype(int), len(loop) - 1)
    return _anchored_bridge(ring, loop, at)


def _densify_rings(rings: np.ndarray, max_spacing: float) -> np.ndarray:
    """*rings* (frames, points, 3) with rings interpolated between neighbouring
    frames until their centroids are at most *max_spacing* apart."""
    centroids = rings.mean(axis=1)
    gaps = np.linalg.norm(np.diff(centroids, axis=0), axis=1)
    steps = np.maximum(1, np.ceil(gaps / max_spacing).astype(int))
    out = [rings[:1]]
    for i, n in enumerate(steps):
        t = (np.arange(1, n + 1) / n)[:, None, None]
        out.append((1.0 - t) * rings[i] + t * rings[i + 1])
    return np.concatenate(out)


def _tube_faces(rings: np.ndarray) -> np.ndarray:
    """Quad-strip faces between consecutive rings, wound like ``geometry_to_trimesh``
    (outward)."""
    k, n = rings.shape[:2]
    i = np.arange(k - 1)[:, None] * n
    j = np.arange(n)[None]
    a, b = i + j, i + (j + 1) % n
    c, d = b + n, a + n
    faces = np.concatenate(
        [np.stack([a, b, d], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)]
    )
    v = rings.reshape(-1, 3)
    tri = v[faces[0]]
    normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    if np.dot(normal, tri.mean(axis=0) - rings[0].mean(axis=0)) < 0:
        faces = faces[:, ::-1]
    return faces


class _Lumen:
    """The intravascular lumen as rings: centroid, axis and contour per ring."""

    def __init__(self, rings: np.ndarray) -> None:
        self.centroids = rings.mean(axis=1)
        tangents = np.gradient(self.centroids, axis=0)
        self.tangents = tangents / np.linalg.norm(tangents, axis=1, keepdims=True)
        self.rings = list(rings - self.centroids[:, None])
        steps = np.linalg.norm(np.diff(self.centroids, axis=0), axis=1)
        self.spacing = float(steps.mean()) if len(steps) else 1.0
        self.arclength = np.concatenate([[0.0], np.cumsum(steps)])
        self.radii = np.array([np.linalg.norm(r, axis=1).mean() for r in self.rings])
        self.tree = cKDTree(self.centroids)

    def position(self, points: np.ndarray) -> np.ndarray:
        """Arc length along the lumen axis of each point, from the first ring."""
        frames = self.nearest_frame(points)
        along = ((points - self.centroids[frames]) * self.tangents[frames]).sum(axis=1)
        return self.arclength[frames] + along

    def basis(self, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per frame, *direction* made normal to the frame's tangent, and the
        tangent crossed with that: the two in-plane axes of each frame."""
        d = direction[None] - (self.tangents @ direction)[:, None] * self.tangents
        # Zero only where *direction* runs along the vessel, far from the branch.
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        return d, np.cross(self.tangents, d)

    def nearest_frame(self, points: np.ndarray) -> np.ndarray:
        return self.tree.query(points)[1]

    def hole_span(self, end_rings: int = 2) -> tuple[float, float]:
        """Positions along the axis a hole must lie strictly between: past
        the *end_rings* rings at each end.  The end ring joins the stitch's
        patch and the one next to it becomes the hole's rim at the nearest."""

        def along(frame: int) -> np.ndarray:
            return self.arclength[frame] + self.rings[frame] @ self.tangents[frame]

        if len(self.rings) < 2 * end_rings + 1:
            return np.inf, -np.inf
        return (
            float(max(along(k).max() for k in range(end_rings))),
            float(min(along(-1 - k).min() for k in range(end_rings))),
        )

    def _local(self, points: np.ndarray):
        """Nearest frame, position along its axis, radial offset and wall radius
        towards each point (the radius of the contour point most in its direction)."""
        frame = self.nearest_frame(points)
        q = points - self.centroids[frame]
        t = self.tangents[frame]
        along = (q * t).sum(axis=1)
        radial = q - along[:, None] * t
        wall = np.empty(len(points))
        for i, (f, d) in enumerate(zip(frame, radial)):
            ring = self.rings[f]
            radii = np.linalg.norm(ring, axis=1)
            wall[i] = radii[np.argmax(ring @ d / np.maximum(radii, 1e-12))]
        return frame, along, radial, wall

    def outside_by(self, points: np.ndarray) -> np.ndarray:
        """Radial distance of each point outside the wall (negative inside)."""
        _, _, radial, wall = self._local(points)
        return np.linalg.norm(radial, axis=1) - wall


def _loose_pieces(mesh: trimesh.Trimesh) -> list[np.ndarray]:
    """Vertex indices of every connected piece but the largest."""
    n = len(mesh.vertices)
    edges = mesh.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    used = np.zeros(n, dtype=bool)
    used[mesh.faces.ravel()] = True
    sizes = np.bincount(labels[used], minlength=labels.max() + 1)
    main = int(np.argmax(sizes))
    return [
        np.flatnonzero(used & (labels == c))
        for c in np.flatnonzero(sizes >= _MIN_PIECE_VERTICES)
        if c != main
    ]


def _off_path_pieces(mesh: trimesh.Trimesh, results: dict) -> list[np.ndarray]:
    """The loose pieces most of whose vertices are ``"off_path_points"``."""
    off_path = set(map(tuple, results.get("off_path_points", [])))
    pieces = []
    for piece in _loose_pieces(mesh):
        coords = [tuple(v) for v in mesh.vertices[piece]]
        if 2 * sum(c in off_path for c in coords) > len(coords):
            pieces.append(piece)
    return pieces


def _root_branches(
    coords: np.ndarray, results: dict, tree: PyDiscretizedVesselTree
) -> list[tuple[str, int]]:
    """``(vessel, branch id)`` of each side branch a loose piece starts with,
    most vertices first.

    The piece holds the cut-off branches and the branches growing out of them.
    A branch it starts with is one whose parent is not in the piece (the main
    vessel aside: a strip of it may stay on a piece) and that has at least
    ``_MIN_PIECE_VERTICES`` vertices in it.  Usually that is one branch; two
    that leave the removed segment side by side can share a stub and so one
    piece.
    """
    piece = set(map(tuple, coords))
    found: list[tuple[int, str, int]] = []
    for vessel in _VESSELS:
        nodes = getattr(tree, vessel)
        votes = {
            k: len(piece.intersection(map(tuple, pts)))
            for k, pts in results.get(f"{vessel}_branches", {}).items()
        }
        present = {k for k, v in votes.items() if v and k != 0}
        for k in present:
            node = nodes.get(k)
            if node is None or votes[k] < _MIN_PIECE_VERTICES:
                continue
            if node.parent is not None and node.parent[0] in present:
                continue
            found.append((votes[k], vessel, k))
    return [(vessel, k) for _, vessel, k in sorted(found, reverse=True)]


def _cut_branch(
    vertices: np.ndarray,
    faces: np.ndarray,
    piece: np.ndarray,
    contour: PyContour,
) -> tuple[trimesh.Trimesh, np.ndarray] | str:
    """Cut *piece* at the plane of *contour*, keeping the distal side.

    Returns the cut piece, left open at the cut, and its rim (ordered, on the
    plane), or why the cut failed.
    """
    local = np.full(len(vertices), -1)
    local[piece] = np.arange(len(piece))
    piece_faces = local[faces[np.isin(faces[:, 0], piece)]]
    try:
        cut = _cut_mesh_at_contour(
            [tuple(v) for v in vertices[piece].tolist()],
            piece_faces.tolist(),
            contour,
            keep="distal",
        )
    except ValueError as err:
        return str(err)
    cut_vertices = np.asarray(cut[0], dtype=np.float64)
    cut_faces = np.asarray(cut[1], dtype=np.int64)
    ring, centroid = cut[2], cut[3]
    # Drop the cap: the cut stays open for the bridge.
    open_faces = cut_faces[~(cut_faces == centroid).any(axis=1)]
    # Only what hangs off this ring: a sibling sharing the piece's stub may
    # not be separated from the branch by the cut, and is cut on its own.
    n = len(cut_vertices)
    edges = open_faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    labels = connected_components(graph, directed=False)[1]
    open_faces = open_faces[np.isin(labels[open_faces[:, 0]], labels[ring])]
    return _with_faces(cut_vertices, open_faces), cut_vertices[ring]


def _branch_path(
    centerline: PyCenterline, branch_id: int, start: np.ndarray
) -> np.ndarray:
    """*start*, then the points of the branch's centerline proximal of it, back
    to the branch's first point."""
    cl = np.asarray(centerline.get_branch(branch_id).points_as_tuples(), dtype=float)
    i = int(np.argmin(np.linalg.norm(cl - start, axis=1)))
    # Leave out the nearest point if it lies distal of *start*.
    ahead = cl[i + 1] - cl[i] if i + 1 < len(cl) else cl[i] - cl[i - 1]
    if np.dot(cl[i] - start, ahead) > 0.0:
        i -= 1
    return np.vstack([start[None], cl[i::-1]]) if i >= 0 else start[None]


def _sweep_ring(ring: np.ndarray, path: np.ndarray) -> np.ndarray:
    """*ring* carried along the polyline *path* (which starts at the ring's
    centre), one layer per path point: shape (layers, points, 3), the first
    layer *ring* itself.

    Each layer lies across the path, turned from the one before by the
    smallest rotation taking the path's direction there to the direction
    here (so the ring does not spin about the path).  The direction is taken
    over a window of the ring's radius, so a noisy centerline does not make
    the layers wobble.  A layer that would not lie wholly ahead of the last
    one kept (the path bends tighter than the ring is wide, or repeats a
    point) is left out.
    """
    if len(path) < 2:
        return ring[None]
    rel = ring - path[0]
    spread = rel - rel.mean(axis=0)
    radius = float(np.linalg.norm(spread, axis=1).mean())
    tangents = _path_tangents(path, max(radius, 1e-6))
    # The cut plane's normal, pointing along the path.
    normal = np.linalg.svd(spread, full_matrices=False)[2][-1]
    if np.dot(normal, tangents[0]) < 0.0:
        normal = -normal

    layers = [ring]
    rotation = np.eye(3)
    facing = normal
    for point, tangent in zip(path[1:], tangents[1:]):
        turn = _min_rotation(facing, tangent)
        if turn is None:
            continue
        candidate = point + rel @ (turn @ rotation).T
        step = candidate - layers[-1]
        if (step @ facing).min() <= 1e-6 or (step @ tangent).min() <= 1e-6:
            continue
        layers.append(candidate)
        rotation = turn @ rotation
        facing = tangent
    return np.stack(layers)


def _path_tangents(path: np.ndarray, window: float) -> np.ndarray:
    """Unit direction of the polyline *path* at each of its points, from the
    points *window* behind and ahead of it along the path (clamped to its ends)."""
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(steps)])
    if s[-1] < 1e-12:
        return np.tile([1.0, 0.0, 0.0], (len(path), 1))

    def at(q: np.ndarray) -> np.ndarray:
        q = np.clip(q, 0.0, s[-1])
        return np.column_stack([np.interp(q, s, path[:, i]) for i in range(3)])

    t = at(s + window) - at(s - window)
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)


def _min_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Smallest rotation taking unit vector *a* to unit vector *b* (Rodrigues),
    or ``None`` when *b* points (almost) opposite *a*."""
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -1.0 + 1e-6:
        return None
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c)


def _imprint(
    layers: np.ndarray, wall: trimesh.Trimesh
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Follow each ring point through *layers* (from :func:`_sweep_ring`) and
    find where it first meets the *wall* surface.

    Returns each point's imprint, whether it met the wall at all, and how far
    along its way through the layers it got there.  A point that never meets
    the wall stays in the last layer.
    """
    n = layers.shape[1]
    out = layers[-1].copy()
    hit = np.zeros(n, dtype=bool)
    travelled = np.zeros(n)
    reach = np.linalg.norm(np.diff(layers, axis=0), axis=2).sum(axis=0)
    triangles = wall.vertices[wall.faces]
    for a, b in itertools.pairwise(layers):
        todo = np.flatnonzero(~hit)
        if len(todo) == 0:
            break
        origins, ends = a[todo], b[todo]
        step = ends - origins
        length = np.linalg.norm(step, axis=1)
        # Only the triangles around this step.
        lo = np.minimum(origins, ends).min(axis=0)
        hi = np.maximum(origins, ends).max(axis=0)
        near = (triangles.max(axis=1) >= lo).all(axis=1) & (
            triangles.min(axis=1) <= hi
        ).all(axis=1)
        moving = length > 1e-12
        if near.any() and moving.any():
            direction = step / np.maximum(length, 1e-12)[:, None]
            dist = _ray_triangle_t(origins, direction, triangles[near]).min(axis=1)
            met = moving & (dist <= length)
            out[todo[met]] = origins[met] + dist[met, None] * direction[met]
            hit[todo[met]] = True
            reach[todo[met]] = travelled[todo[met]] + dist[met]
        travelled[todo] += length
    return out, hit, reach


def _layers_short_of_wall(layers: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """The leading *layers* every point of which is still on its way to its
    imprint (*reach*, from :func:`_imprint`), by more than a quarter of the
    typical step between layers: the bridge's rings.  The first layer (the cut
    ring) is always kept."""
    if len(layers) < 2:
        return layers
    steps = np.linalg.norm(np.diff(layers, axis=0), axis=2)
    gap = 0.25 * float(np.median(steps.mean(axis=1)))
    travelled = np.vstack([np.zeros(layers.shape[1]), np.cumsum(steps, axis=0)])
    short = np.asarray((travelled < reach - gap).all(axis=1))
    short[0] = True
    end = int(np.argmin(short)) if not short.all() else len(layers)
    return layers[:end]


def _ray_triangle_t(
    origins: np.ndarray, directions: np.ndarray, triangles: np.ndarray
) -> np.ndarray:
    """Distance along each unit direction from each origin to each of
    *triangles* (F, 3, 3), ``inf`` where the ray misses it (Moller-Trumbore).
    Returns an array (rays, triangles)."""
    v0 = triangles[:, 0]
    e1 = triangles[:, 1] - v0
    e2 = triangles[:, 2] - v0
    d = directions[:, None, :]
    p = np.cross(d, e2[None])
    det = (e1[None] * p).sum(axis=2)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    rel = origins[:, None, :] - v0[None]
    u = (rel * p).sum(axis=2) * inv
    q = np.cross(rel, e1[None])
    v = (q * d).sum(axis=2) * inv
    t = (q * e2[None]).sum(axis=2) * inv
    eps = 1e-9
    valid = ok & (u >= -eps) & (v >= -eps) & (u + v <= 1.0 + eps) & (t >= -eps)
    return np.where(valid, t, np.inf)


def _meshes_cross(a: trimesh.Trimesh, b: trimesh.Trimesh) -> bool:
    """Whether the surfaces *a* and *b* cut through each other: an edge of one
    passes through a triangle of the other (touching at an edge's end does not
    count)."""
    lo = np.maximum(a.bounds[0], b.bounds[0])
    hi = np.minimum(a.bounds[1], b.bounds[1])
    if (lo > hi).any():
        return False
    return _edges_pierce(a, b, lo, hi) or _edges_pierce(b, a, lo, hi)


def _edges_pierce(
    a: trimesh.Trimesh, b: trimesh.Trimesh, lo: np.ndarray, hi: np.ndarray
) -> bool:
    """Whether an edge of *a* passes through a triangle of *b*, looking only
    within the box *lo*-*hi* both lie in."""

    def in_box(pts: np.ndarray) -> np.ndarray:
        return (pts.max(axis=1) >= lo).all(axis=1) & (pts.min(axis=1) <= hi).all(axis=1)

    triangles = b.triangles[in_box(b.triangles)]
    edges = a.vertices[a.edges_unique]
    edges = edges[in_box(edges)]
    if len(triangles) == 0 or len(edges) == 0:
        return False
    step = edges[:, 1] - edges[:, 0]
    length = np.linalg.norm(step, axis=1)
    keep = length > 1e-12
    edges, step, length = edges[keep], step[keep], length[keep]
    for chunk in range(0, len(edges), 256):
        sl = slice(chunk, chunk + 256)
        t = _ray_triangle_t(edges[sl, 0], step[sl] / length[sl, None], triangles)
        span = length[sl, None]
        if ((t > 1e-6 * span) & (t < (1.0 - 1e-6) * span)).any():
            return True
    return False


def _in_polygon(xy: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even-odd test of points *xy* (N, 2) against the closed polygon *poly* (M, 2)."""
    x, y = xy[:, :1], xy[:, 1:]
    x1, y1 = poly[None, :, 0], poly[None, :, 1]
    x2, y2 = np.roll(poly[:, 0], -1)[None], np.roll(poly[:, 1], -1)[None]
    crosses = (y1 > y) != (y2 > y)
    dy = np.where(y2 != y1, y2 - y1, 1e-12)
    x_at = x1 + (y - y1) * (x2 - x1) / dy
    return (crosses & (x < x_at)).sum(axis=1) % 2 == 1


class _Footprint:
    """A hole outline on the intravascular wall, around the side facing a branch.

    A point on the wall is given as ``(s, a)``: arc length along the lumen
    axis, and arc length around it from the side facing the branch, measured
    on a circle of the lumen's radius at the branch.  The outline is built
    from *points* on (or, where a wide branch misses the wall, outside) the
    wall, each placed on the wall in the direction it lies from the axis.  Its
    arc is narrowed towards the branch side to at most *max_fraction* of the
    circumference, and an end running past an end of the lumen is moved in,
    clear of its *end_rings* rings there (see :meth:`_fit_between_ends`;
    *hit* says which points met the wall).
    """

    def __init__(
        self,
        lumen: _Lumen,
        points: np.ndarray,
        towards: np.ndarray,
        max_fraction: float,
        hit: np.ndarray | None = None,
        end_rings: int = 2,
    ) -> None:
        self.lumen = lumen
        self.end_rings = end_rings
        met = np.ones(len(points), bool) if hit is None else hit
        frame = int(lumen.nearest_frame(points.mean(axis=0)[None])[0])
        self.d, self.e = lumen.basis(towards - lumen.centroids[frame])
        self.radius = float(lumen.radii[frame])
        sa = self.wall_coords(points, lumen.nearest_frame(points))
        limit = np.pi * max_fraction * self.radius
        widest = np.abs(sa[:, 1]).max()
        self.narrowed = min(1.0, limit / widest) if widest > 0 else 1.0
        s, self.moved_in, self.overrun = self._fit_between_ends(sa[:, 0], met)
        self.outline = np.column_stack([s, sa[:, 1] * self.narrowed])
        #: Outline points still where their point met the wall.
        self.kept = (s == sa[:, 0]) if self.narrowed == 1.0 else np.zeros(len(s), bool)
        self.center = self.outline.mean(axis=0)
        rel = self.outline - self.center
        angles = np.arctan2(rel[:, 1], rel[:, 0])
        order = np.argsort(angles)
        self._angles = angles[order]
        self._radii = np.linalg.norm(rel, axis=1)[order]
        self._ring_angles: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _fit_between_ends(
        self, s: np.ndarray, hit: np.ndarray
    ) -> tuple[np.ndarray, dict[str, float], tuple[str, float] | None]:
        """Outline positions *s* along the lumen, kept clear of its ends.

        Past an end (see :meth:`_Lumen.hole_span`), points that missed the
        wall (not *hit*: they have no imprint, only the place the sweep ended)
        are brought in to the furthest point that met it, and what still runs
        past is squeezed towards the outline's middle until it fits.  The
        other side stays as it is.

        Returns the positions, how far (mm) each end that met the wall past
        the lumen's end was moved in, and
        ``(end, mm)`` when the outline cannot be fitted: its middle lies past
        the end, or its part on that side would be squeezed to less than
        ``_MIN_END_SQUEEZE`` of its length.
        """
        lo, hi = self.lumen.hole_span(self.end_rings)
        core = s[hit] if hit.any() else s
        middle = 0.5 * (core.min() + core.max())
        out = s.copy()
        moved: dict[str, float] = {}
        for end, bound, sign in (("proximal", lo, -1.0), ("distal", hi, 1.0)):
            if (sign * (s - bound)).max() < 0.0:
                continue
            past = float((sign * (core - bound)).max())
            room = sign * (bound - middle) - _END_CLEARANCE
            reach = float((sign * (core - middle)).max())
            if room <= 0.0 or room < _MIN_END_SQUEEZE * reach:
                return s, {}, (end, max(past, 0.0))
            side = sign * (s - middle) > 0.0
            off = np.minimum(sign * (s[side] - middle), reach)
            out[side] = middle + sign * off * min(1.0, room / reach)
            if past > -_END_CLEARANCE:
                moved[end] = past + _END_CLEARANCE
        return out, moved, None

    def wall_coords(self, points: np.ndarray, frames: np.ndarray) -> np.ndarray:
        """``(s, a)`` of wall *points*, each on the ring of its frame."""
        lumen = self.lumen
        q = points - lumen.centroids[frames]
        s = lumen.arclength[frames] + (q * lumen.tangents[frames]).sum(axis=1)
        theta = np.arctan2(
            (q * self.e[frames]).sum(axis=1), (q * self.d[frames]).sum(axis=1)
        )
        return np.column_stack([s, theta * self.radius])

    def contains(self, sa: np.ndarray) -> np.ndarray:
        return _in_polygon(sa, self.outline)

    def _wall_radius(self, frame: int, theta: np.ndarray) -> np.ndarray:
        if frame not in self._ring_angles:
            ring = self.lumen.rings[frame]
            angles = np.arctan2(ring @ self.e[frame], ring @ self.d[frame])
            order = np.argsort(angles)
            self._ring_angles[frame] = (
                angles[order],
                np.linalg.norm(ring, axis=1)[order],
            )
        angles, radii = self._ring_angles[frame]
        return np.interp(theta, angles, radii, period=2 * np.pi)

    def _wall_point(self, frame: int, theta: np.ndarray) -> np.ndarray:
        r = self._wall_radius(frame, theta)
        return self.lumen.centroids[frame] + r[:, None] * (
            np.cos(theta)[:, None] * self.d[frame]
            + np.sin(theta)[:, None] * self.e[frame]
        )

    def to_wall(self, sa: np.ndarray) -> np.ndarray:
        """3D wall points at ``(s, a)``, interpolated between the two frames around each."""
        lumen = self.lumen
        k = np.interp(sa[:, 0], lumen.arclength, np.arange(len(lumen.arclength)))
        k0 = np.clip(np.floor(k).astype(int), 0, len(lumen.arclength) - 2)
        f = (k - k0)[:, None]
        theta = sa[:, 1] / self.radius
        out = np.empty((len(sa), 3))
        for frame in np.unique(k0):
            m = k0 == frame
            p0 = self._wall_point(frame, theta[m])
            p1 = self._wall_point(frame + 1, theta[m])
            out[m] = (1.0 - f[m]) * p0 + f[m] * p1
        return out

    def anchor(
        self, rim: np.ndarray, frames: np.ndarray, anchors: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | str:
        """Lay the hole's rim, *rim* (ordered wall points), onto the outline.

        Outline point ``j`` gets one rim vertex of its own, placed exactly at
        ``anchors[j]``; the rim vertices between two of those are spread
        evenly along the outline between them.  The rim keeps its order: it
        is turned to run the same way as the outline and started at the
        vertex nearest outline point 0.

        Returns the order of *rim* that does that, the new rim positions in
        that order and the rim index of each outline point, or why the rim
        cannot hold the outline.
        """
        n, m = len(self.outline), len(rim)
        if m < n:
            return (
                f"the hole's rim has {m} points, fewer than the {n} of the branch "
                "ring; lower max_ring_spacing_mm"
            )
        sa = self.wall_coords(rim, frames)
        order: np.ndarray = np.arange(m)
        if np.sign(_area_2d(sa)) != np.sign(_area_2d(self.outline)):
            order = order[::-1]
        closed = np.vstack([self.outline, self.outline[:1]])
        seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        along = np.concatenate([[0.0], np.cumsum(seg)])
        total = along[-1]
        param = _polyline_param(sa[order], closed, along)
        # Start at the vertex nearest outline point 0.
        gap = np.minimum(param, total - param)
        order = np.roll(order, -int(np.argmin(gap)))
        param = np.roll(param, -int(np.argmin(gap))) % total
        param[0] = 0.0
        at = np.zeros(n, dtype=int)
        for j in range(1, n):
            nearest = int(np.argmin(np.abs(param - along[j])))
            at[j] = min(max(nearest, at[j - 1] + 1), m - (n - j))
        ends = np.append(at[1:], m)
        target = np.empty((m, 2))
        for j in range(n):
            count = ends[j] - at[j]
            f = (np.arange(count) / count)[:, None]
            target[at[j] : ends[j]] = (1.0 - f) * closed[j] + f * closed[j + 1]
        laid = self.to_wall(target)
        laid[at] = anchors
        return order, laid, at


def _polyline_param(
    points: np.ndarray, closed: np.ndarray, along: np.ndarray
) -> np.ndarray:
    """Arc length along the polyline *closed* (cumulative lengths *along*) of
    the nearest point to each of *points* (2D)."""
    a, b = closed[:-1], closed[1:]
    d = b - a
    dd = np.maximum((d * d).sum(axis=1), 1e-24)
    rel = points[:, None, :] - a[None]
    t = np.clip((rel * d[None]).sum(axis=2) / dd[None], 0.0, 1.0)
    dist = np.linalg.norm(rel - t[..., None] * d[None], axis=2)
    k = np.argmin(dist, axis=1)
    rows = np.arange(len(points))
    return along[k] + t[rows, k] * np.sqrt(dd[k])


def _densify_rim(
    state: _WallState, faces: np.ndarray, rim: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Insert vertices along the hole's *rim* until it has *n* (see
    :func:`~.boundary._densify_boundary`), added to *state*.

    Returns the faces and the rim, in order.  An added vertex lies on the
    frame of the nearest rim vertex.
    """
    mesh = trimesh.Trimesh(state.vertices, faces, process=False)
    dense, ring = _densify_boundary(mesh, [tuple(v) for v in state.vertices[rim]], n)
    old = len(state.vertices)
    added = np.asarray(dense.vertices[old:])
    nearest = cKDTree(state.vertices[rim]).query(added)[1]
    state.vertices = np.asarray(dense.vertices)
    state.owner = np.concatenate([state.owner, np.full(len(added), -1)])
    state.frame = np.concatenate([state.frame, state.frame[rim][nearest]])
    index = {tuple(v): i for i, v in enumerate(state.vertices)}
    return np.asarray(dense.faces), np.array([index[p] for p in ring])


def _cut_footprint(
    state: _WallState, footprint: _Footprint
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | str:
    """Remove the intravascular wall inside *footprint*.

    Returns the remaining faces, the removed vertices and the hole's rim, or why
    there is no hole.  Neither the hole nor its rim may reach a vertex an
    earlier hole owns (its hole, rim or the band around the rim), so two holes
    keep at least one vertex between their rims.
    """
    vertices, faces = state.vertices, state.faces
    frames = state.frame
    hole = np.flatnonzero(footprint.contains(footprint.wall_coords(vertices, frames)))
    if len(hole) == 0:
        return "its footprint covers no intravascular vertex"
    rows = frames[hole]
    last = len(footprint.lumen.centroids) - 1
    if rows.min() <= 1 or rows.max() >= last - 1:
        return "its footprint reaches the end of the intravascular segment"

    # Before the rim: a hole inside an earlier one has no rim of its own.
    taken = state.owner[hole]
    if (taken >= 0).any():
        return f"{_OVERLAPS}{state.names[int(taken[taken >= 0][0])]}"

    kept = faces[~np.isin(faces, hole).any(axis=1)]
    removed_faces = faces[np.isin(faces, hole).any(axis=1)]
    seeds = set(np.setdiff1d(removed_faces.ravel(), hole).tolist())
    extra, rings = clean_open_boundary(
        kept, vertices, seeds, target_n=1, despike_cos=_RIM_SPIKE_COS
    )
    if extra:
        if np.isin(frames[np.asarray(list(extra))], [0, last]).any():
            return _RIM_INTO_END
        kept = kept[~np.isin(kept, list(extra)).any(axis=1)]
        hole = np.union1d(hole, list(extra))
    if not rings:
        return "the hole has no clean rim"
    rim = np.asarray(rings[0])
    owners = state.owner[np.concatenate([hole, rim])]
    if (owners >= 0).any():
        other = state.names[int(owners[owners >= 0][0])]
        return f"{_OVERLAPS}{other}"
    return kept, hole, rim


def _area_2d(xy: np.ndarray) -> float:
    """Signed area (twice) of the closed polygon *xy*, positive anticlockwise."""
    x, y = xy[:, 0], xy[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _anchored_bridge(
    ring: np.ndarray, rim: np.ndarray, at: np.ndarray
) -> trimesh.Trimesh:
    """Triangle strip between the branch's cut *ring* and the hole's *rim*,
    with ``ring[j]`` joined to ``rim[at[j]]``.

    Between two such pairs, the first half of the rim vertices fan to
    ``ring[j]``, the second half to ``ring[j + 1]``, so nothing twists.  The
    winding matches :func:`~multimodars.ccta.stitching.core._stitch_rings`.
    """
    n, m = len(ring), len(rim)
    faces: list[tuple[int, int, int]] = []
    for j in range(n):
        b0, b1 = j, (j + 1) % n
        end = at[j + 1] if j + 1 < n else m
        run = [n + (k % m) for k in range(at[j], end + 1)]
        mid = (len(run) - 1) // 2
        faces += [(b0, run[t + 1], run[t]) for t in range(mid)]
        faces.append((b0, b1, run[mid]))
        faces += [(b1, run[t + 1], run[t]) for t in range(mid, len(run) - 1)]
    return trimesh.Trimesh(
        vertices=np.vstack([ring, rim]),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )


def _layered_bridge(
    layers: np.ndarray, rim: np.ndarray, at: np.ndarray
) -> trimesh.Trimesh:
    """The bridge from the cut ring (``layers[0]``) to the hole's *rim*: a
    strip between each two consecutive *layers*, point ``j`` joined to point
    ``j``, then :func:`_anchored_bridge` from the last layer to the rim."""
    k, n = layers.shape[:2]
    one_to_one = np.asarray(_anchored_bridge(layers[0], layers[0], np.arange(n)).faces)
    faces = [one_to_one + i * n for i in range(k - 1)]
    faces.append(np.asarray(_anchored_bridge(layers[-1], rim, at).faces) + (k - 1) * n)
    return trimesh.Trimesh(
        vertices=np.vstack([layers.reshape(-1, 3), rim]),
        faces=np.vstack(faces),
        process=False,
    )


def _with_faces(vertices: np.ndarray, faces: np.ndarray) -> trimesh.Trimesh:
    out = trimesh.Trimesh(vertices=vertices.copy(), faces=faces, process=False)
    out.remove_unreferenced_vertices()
    return out
