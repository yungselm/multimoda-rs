"""Cutting the labelled CCTA mesh at a plane, with its vertex labels kept in step.

Shared by :func:`~multimodars.cut_at_slice` (capped outlets) and the stitch
(open, planar rims to join the intravascular geometry to).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..multimodars import LabelledCut
from ..multimodars import cut_labelled_mesh as _cut_labelled_mesh

if TYPE_CHECKING:
    from ..multimodars import PyContour

__all__ = ["LabelledCut", "cut_labelled_mesh"]


def cut_labelled_mesh(
    results: dict,
    contour: PyContour,
    keep: str,
    search_radius_factor: float = 2.0,
    snap_fraction: float = 0.2,
    cap: bool = True,
) -> LabelledCut:
    """Cut ``results["mesh"]`` at the plane of *contour* and update the labels.

    See :func:`~multimodars.cut_at_slice` for *keep*, *search_radius_factor*
    and *snap_fraction*.  Removed vertices are dropped from every vertex list
    and snapped ones moved; the new ring (and cap) vertices join the labels
    most of the ring's kept neighbours carry.  With *cap* ``False`` the ring is
    left open.  Runs in Rust.

    Returns
    -------
    LabelledCut
        ``results`` (a new dict with the cut ``"mesh"`` and every vertex list
        updated to it), ``ring`` (the ring vertices on the plane, in order),
        ``cap`` (the cap closing the ring: ring in order, then the centre; or
        ``None`` when the cut was left open), ``kept_side`` (``"proximal"`` or
        ``"distal"``) and ``n_kept`` (vertices of the input mesh that stayed).

    Raises
    ------
    ValueError
        If no closed ring of the mesh encloses the contour's centroid, the ring
        does not separate the mesh, or the cap would fold over.
    """
    return _cut_labelled_mesh(
        results, contour, keep, search_radius_factor, snap_fraction, cap
    )
