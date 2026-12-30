from __future__ import annotations

from pathlib import Path

from ..multimodars import PyCenterline
from ..multimodars import centerline_to_obj as _centerline_to_obj
from ..multimodars import export_section_stl as _export_section_stl


def centerline_to_obj(cl: PyCenterline, filename: Path | str) -> None:
    """
    Write out a centerline as an OBJ with:
      - vertex positions (v x y z)
      - vertex normals (vn nx ny nz), if normals are set
      - a single poly-line (l 1 2 3 ... N)

    Points with a coordinate that is not finite are left out.

    Args:
        cl:        A PyCenterline instance
        filename:  Path to write (e.g. "my_centerline.obj")
    """
    _centerline_to_obj(cl, filename)


def export_section_stl(
    results: dict,
    type: str = "all",
    output_dir: Path | str | None = None,
) -> None:
    """Export the mesh (or a labeled sub-region) as an STL file.

    Parameters
    ----------
    results : dict
        Labeled results dictionary containing ``"mesh"`` and the point-label
        lists produced by :func:`multimodars.ccta.label` / :func:`multimodars.ccta.scale`.
    type : str, optional
        Which region to export.  One of:

        * ``"all"``   - the full mesh as-is.
        * ``"aorta"`` - only the aorta region.
        * ``"rca"``   - only the RCA region (includes adjacent aorta ring).
        * ``"lca"``   - only the LCA region (includes adjacent aorta ring).

        Default is ``"all"``.
    output_dir : Path, str, or None, optional
        Directory in which to write the STL file.  Defaults to the current
        working directory when ``None``.
    """
    _export_section_stl(results, type, output_dir)
