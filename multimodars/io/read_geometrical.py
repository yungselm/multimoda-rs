from __future__ import annotations

from pathlib import Path

import trimesh

from ..multimodars import read_mesh as _read_mesh


def read_mesh(path: Path | str) -> trimesh.base.Trimesh:
    """Load a mesh from an STL file and attempt lightweight repairs.

    - Accepts Path or str.
    - The file is a binary or a text STL file. The solids of a text file
      become one mesh.
    - Performs basic cleanups and attempts to fill small holes.
    - Returns a Trimesh even if not watertight (warns in that case).

    Parameters
    ----------
    path : Path or str
        The STL file.

    Returns
    -------
    trimesh.Trimesh
        The mesh: vertices of the file that agree to eight decimals are one
        vertex, double faces and faces without area are removed, the faces
        wind consistently and outwards, and holes of three or four edges are
        closed.

    Raises
    ------
    FileNotFoundError
        If there is no file at *path*.
    RuntimeError
        If the file is not an STL file or cannot be read.

    Warns
    -----
    RuntimeWarning
        If the mesh is not watertight after the repairs.
    """
    return _read_mesh(path)
