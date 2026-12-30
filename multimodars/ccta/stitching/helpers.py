"""Planes and the mesh layers behind a ring, as the stitch needs them.

Everything here runs in Rust (``src/ccta/stitching/helpers.rs``); the names are
kept for the modules that still call them.
"""

from __future__ import annotations

from ...multimodars import clamp_to_plane as _clamp_to_plane
from ...multimodars import (
    enforce_layer_gap_from_plane as _enforce_layer_gap_from_plane,
)
from ...multimodars import fast_fix_normals as _fast_fix_normals
from ...multimodars import plane_normal_svd as _plane_normal_svd
from ...multimodars import shift_plane_clear_of as _shift_plane_clear_of

__all__ = [
    "_clamp_to_plane",
    "_enforce_layer_gap_from_plane",
    "_fast_fix_normals",
    "_plane_normal_svd",
    "_shift_plane_clear_of",
]
