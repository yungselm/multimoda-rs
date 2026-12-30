"""Tests for the multimodars.io module: geometry files.

Covers:
  - read_geometrical: read_mesh (binary and text STL give what trimesh loads,
                the repairs, what it warns about and raises)
  - write_geometries: export_section_stl (the four sections, where the file
                goes, what it raises), centerline_to_obj (the file and the
                message)
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
import trimesh

import multimodars as mm
from multimodars.io.read_geometrical import read_mesh
from multimodars.io.write_geometries import centerline_to_obj, export_section_stl

_STL_TRIANGLE = np.dtype(
    [("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attributes", "<u2")]
)


def _sphere() -> trimesh.Trimesh:
    return trimesh.creation.icosphere(subdivisions=2, radius=5.0)


def _raw(vertices, faces) -> trimesh.Trimesh:
    return trimesh.Trimesh(
        np.asarray(vertices, float), np.asarray(faces), process=False
    )


def _write_binary(path: Path, mesh: trimesh.Trimesh) -> Path:
    path.write_bytes(trimesh.exchange.stl.export_stl(mesh))
    return path


def _write_text(path: Path, *meshes: trimesh.Trimesh) -> Path:
    path.write_text("\n".join(trimesh.exchange.stl.export_stl_ascii(m) for m in meshes))
    return path


def _read_without_warning(path) -> trimesh.Trimesh:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return read_mesh(path)


def _stl_triangles(path: Path) -> np.ndarray:
    data = path.read_bytes()
    assert data[:80] == bytes(80)
    count = int(np.frombuffer(data[80:84], "<u4")[0])
    triangles = np.frombuffer(data[84:], _STL_TRIANGLE)
    assert len(triangles) == count
    return triangles


class TestReadMesh:
    def test_binary_file_gives_the_mesh_trimesh_loads(self, tmp_path):
        path = _write_binary(tmp_path / "sphere.stl", _sphere())
        mesh = _read_without_warning(path)
        expected = trimesh.load(path, force="mesh")
        assert isinstance(mesh, trimesh.Trimesh)
        np.testing.assert_array_equal(mesh.vertices, expected.vertices)
        np.testing.assert_array_equal(mesh.faces, expected.faces)
        assert len(mesh.vertices) == 162
        assert mesh.is_watertight
        assert mesh.volume > 0

    def test_text_file_gives_the_mesh_trimesh_loads(self, tmp_path):
        path = _write_text(tmp_path / "sphere.stl", _sphere())
        mesh = _read_without_warning(path)
        expected = trimesh.load(path, force="mesh")
        np.testing.assert_array_equal(mesh.vertices, expected.vertices)
        np.testing.assert_array_equal(mesh.faces, expected.faces)
        # Text keeps more digits than the 32-bit numbers of a binary file.
        binary = read_mesh(_write_binary(tmp_path / "binary.stl", _sphere()))
        assert not np.array_equal(mesh.vertices, binary.vertices)
        np.testing.assert_allclose(mesh.vertices, binary.vertices, atol=1e-6)

    def test_path_may_be_a_str_and_the_extension_upper_case(self, tmp_path):
        path = _write_binary(tmp_path / "SPHERE.STL", _sphere())
        from_path = read_mesh(path)
        from_str = read_mesh(str(path))
        np.testing.assert_array_equal(from_path.vertices, from_str.vertices)
        np.testing.assert_array_equal(from_path.faces, from_str.faces)

    def test_binary_file_may_start_with_solid(self, tmp_path):
        data = bytearray(trimesh.exchange.stl.export_stl(_sphere()))
        data[:26] = b"solid made by some program"
        path = tmp_path / "sphere.stl"
        path.write_bytes(bytes(data))
        assert len(_read_without_warning(path).faces) == 320

    def test_solids_of_a_text_file_become_one_mesh(self, tmp_path):
        moved = _sphere()
        moved.apply_translation([20.0, 0.0, 0.0])
        path = _write_text(tmp_path / "two.stl", _sphere(), moved)
        mesh = _read_without_warning(path)
        assert len(mesh.vertices) == 2 * 162
        assert len(mesh.faces) == 2 * 320
        assert mesh.body_count == 2
        assert mesh.is_watertight

    def test_damage_is_repaired(self, tmp_path):
        sphere = _sphere()
        faces = sphere.faces[1:, ::-1]  # inside out, with a hole of three edges
        faces = np.vstack([faces, faces[:5], [[0, 0, 1]]])  # double and flat faces
        path = _write_binary(tmp_path / "damaged.stl", _raw(sphere.vertices, faces))
        mesh = _read_without_warning(path)
        assert len(mesh.faces) == 320
        assert len(mesh.vertices) == 162
        assert mesh.is_watertight
        assert mesh.is_winding_consistent

    def test_hole_of_four_edges_is_closed(self, tmp_path):
        sphere = _sphere()
        keep = np.ones(len(sphere.faces), dtype=bool)
        keep[sphere.face_adjacency[0]] = False
        path = _write_binary(
            tmp_path / "open.stl", _raw(sphere.vertices, sphere.faces[keep])
        )
        mesh = _read_without_warning(path)
        assert len(mesh.faces) == 320
        assert mesh.is_watertight
        assert mesh.volume == pytest.approx(sphere.volume)

    def test_mixed_winding_is_made_consistent_and_outward(self, tmp_path):
        sphere = _sphere()
        faces = sphere.faces.copy()
        faces[::3] = faces[::3, ::-1]
        path = _write_binary(tmp_path / "mixed.stl", _raw(sphere.vertices, faces))
        mesh = _read_without_warning(path)
        assert mesh.is_winding_consistent
        assert mesh.volume == pytest.approx(sphere.volume)

    def test_mesh_that_stays_open_comes_back_with_a_warning(self, tmp_path):
        tube = trimesh.creation.cylinder(radius=2.0, height=10.0, sections=24)
        side = np.abs(tube.face_normals[:, 2]) < 0.5
        path = _write_binary(
            tmp_path / "tube.stl", _raw(tube.vertices, tube.faces[side])
        )
        with pytest.warns(RuntimeWarning) as caught:
            mesh = read_mesh(path)
        assert [str(w.message) for w in caught] == [
            f"Mesh from {path} is not watertight after repairs"
        ]
        assert len(mesh.faces) == int(side.sum())
        assert not mesh.is_watertight

    def test_file_without_triangles_is_an_empty_mesh(self, tmp_path):
        path = tmp_path / "empty.stl"
        path.write_text("solid nothing\nendsolid nothing\n")
        with pytest.warns(RuntimeWarning, match="not watertight"):
            mesh = read_mesh(path)
        assert mesh.vertices.shape == (0, 3)
        assert mesh.faces.shape == (0, 3)

    def test_missing_file(self, tmp_path):
        path = tmp_path / "not_there.stl"
        with pytest.raises(FileNotFoundError) as error:
            read_mesh(path)
        assert str(error.value) == f"Geometry file not found: {path}"

    @pytest.mark.parametrize("name", ["sphere.obj", "sphere.ply", "sphere"])
    def test_only_stl_files_are_read(self, tmp_path, name):
        path = _write_binary(tmp_path / name, _sphere())
        with pytest.raises(RuntimeError) as error:
            read_mesh(path)
        file_type = path.suffix.lstrip(".")
        assert str(error.value) == (
            f"Failed to load mesh from {path}: file_type '{file_type}' not supported, "
            "only STL files can be read"
        )

    def test_file_that_is_no_stl_file_is_refused(self, tmp_path):
        whole = trimesh.exchange.stl.export_stl(_sphere())
        text = trimesh.exchange.stl.export_stl_ascii(_sphere())
        for name, data in [
            ("cut_off.stl", whole[:-30]),
            ("too_long.stl", whole + bytes(10)),
            ("no_bytes.stl", b""),
            ("words.stl", b"this is no mesh at all\n"),
            ("no_endsolid.stl", text[: text.rindex("endsolid")].encode()),
        ]:
            path = tmp_path / name
            path.write_bytes(data)
            with pytest.raises(RuntimeError) as error:
                read_mesh(path)
            assert str(error.value).startswith(
                f"Failed to load mesh from {path}: not an STL file"
            ), name

    def test_folder_is_refused(self, tmp_path):
        path = tmp_path / "folder.stl"
        path.mkdir()
        with pytest.raises(RuntimeError, match="Failed to load mesh from"):
            read_mesh(path)

    def test_path_has_to_be_a_path(self):
        with pytest.raises(TypeError):
            read_mesh(5)  # type: ignore[arg-type]


def _labelled_box() -> dict:
    """A box whose first three vertices are RCA and whose last four are aorta."""
    box = trimesh.creation.box(extents=(2.0, 3.0, 4.0))
    vertices = [tuple(v) for v in box.vertices.tolist()]
    return {"mesh": box, "rca_points": vertices[:3], "aorta_points": vertices[4:]}


class TestExportSectionStl:
    def test_whole_mesh_is_written_as_binary_stl(self, tmp_path):
        mesh = _raw(_sphere().vertices * 7.123456789, _sphere().faces)
        assert export_section_stl({"mesh": mesh}, "all", tmp_path) is None
        assert [p.name for p in tmp_path.iterdir()] == ["all.stl"]
        written = _stl_triangles(tmp_path / "all.stl")
        np.testing.assert_array_equal(
            written["vertices"], mesh.triangles.astype(np.float32)
        )
        np.testing.assert_allclose(written["normal"], mesh.face_normals, atol=1e-6)
        assert not written["attributes"].any()
        # What trimesh reads back from the file is the mesh.
        back = trimesh.load(tmp_path / "all.stl", force="mesh")
        assert back.is_watertight
        assert back.volume == pytest.approx(mesh.volume, rel=1e-6)

    def test_type_defaults_to_the_whole_mesh(self, tmp_path):
        results = _labelled_box()
        export_section_stl(results, output_dir=tmp_path)
        assert len(_stl_triangles(tmp_path / "all.stl")) == len(results["mesh"].faces)

    def test_coronary_is_written_with_the_faces_that_touch_it(self, tmp_path):
        results = _labelled_box()
        box = results["mesh"]
        export_section_stl(results, "rca", tmp_path)
        touching = (box.faces < 3).any(axis=1)
        written = _stl_triangles(tmp_path / "rca.stl")
        np.testing.assert_array_equal(
            written["vertices"], box.triangles[touching].astype(np.float32)
        )
        assert 0 < len(written) < len(box.faces)

    def test_aorta_is_written_with_the_faces_between_its_vertices(self, tmp_path):
        results = _labelled_box()
        box = results["mesh"]
        export_section_stl(results, "aorta", tmp_path)
        inside = (box.faces >= 4).all(axis=1)
        written = _stl_triangles(tmp_path / "aorta.stl")
        assert len(written) == int(inside.sum()) > 0
        corners = {tuple(v) for v in written["vertices"].reshape(-1, 3).tolist()}
        assert corners == {
            tuple(v) for v in box.vertices[4:].astype(np.float32).tolist()
        }

    def test_vessel_without_vertices_gives_a_file_without_faces(self, tmp_path):
        export_section_stl(_labelled_box(), "lca", tmp_path)
        assert (tmp_path / "lca.stl").read_bytes() == bytes(84)

    def test_aorta_of_unlabelled_results_is_the_whole_mesh(self, tmp_path):
        box = trimesh.creation.box(extents=(2.0, 3.0, 4.0))
        export_section_stl({"mesh": box}, "aorta", tmp_path)
        assert len(_stl_triangles(tmp_path / "aorta.stl")) == len(box.faces)

    def test_folder_is_made_and_may_be_a_str(self, tmp_path):
        folder = tmp_path / "not" / "there" / "yet"
        export_section_stl(_labelled_box(), "rca", str(folder))
        assert (folder / "rca.stl").is_file()

    def test_without_a_folder_the_file_goes_to_the_working_directory(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        export_section_stl(_labelled_box(), "rca")
        assert (tmp_path / "rca.stl").is_file()

    def test_same_function_at_the_top_of_the_package(self):
        assert mm.export_section_stl is export_section_stl
        assert mm.ccta.export_section_stl is export_section_stl

    @pytest.mark.parametrize(
        ("kind", "shown"), [("RCA", "'RCA'"), ("aorta's", '"aorta\'s"'), ("", "''")]
    )
    def test_unknown_type(self, tmp_path, kind, shown):
        with pytest.raises(ValueError) as error:
            export_section_stl(_labelled_box(), kind, tmp_path)
        assert str(error.value) == (
            f"Unknown export type {shown}. Choose one of: 'all', 'aorta', 'rca', 'lca'."
        )
        assert list(tmp_path.iterdir()) == []

    def test_results_without_a_mesh(self, tmp_path):
        with pytest.raises(KeyError, match="mesh"):
            export_section_stl({"rca_points": []}, "all", tmp_path)

    def test_folder_that_is_a_file(self, tmp_path):
        taken = tmp_path / "taken"
        taken.write_text("x")
        with pytest.raises(FileExistsError, match="taken"):
            export_section_stl(_labelled_box(), "all", taken)


def _small_centerline():
    return mm.numpy_to_centerline(
        np.array([[0, 0, 0], [1, 0, 0.5], [2, 0.25, 1], [3, 1, 1]], dtype=float)
    )


class TestCenterlineToObj:
    def test_points_tangents_and_one_line_are_written(self, tmp_path, capsys):
        path = tmp_path / "line.obj"
        assert centerline_to_obj(_small_centerline(), str(path)) is None
        assert path.read_text() == (
            "v 0.000000 0.000000 0.000000\n"
            "v 1.000000 0.000000 0.500000\n"
            "v 2.000000 0.250000 1.000000\n"
            "v 3.000000 1.000000 1.000000\n"
            "vn 0.894427 0.000000 0.447214\n"
            "vn 0.872872 0.218218 0.436436\n"
            "vn 0.800000 0.600000 0.000000\n"
            "vn 0.800000 0.600000 0.000000\n"
            "l 1 2 3 4\n"
        )
        assert capsys.readouterr().out == f"Wrote 4 valid points to {str(path)!r}\n"

    def test_filename_may_be_a_path(self, tmp_path, capsys):
        path = tmp_path / "it's.obj"
        centerline_to_obj(_small_centerline(), path)
        assert path.read_text().count("\n") == 9
        assert capsys.readouterr().out == f"Wrote 4 valid points to {str(path)!r}\n"

    def test_every_point_of_every_branch_is_written(self, tmp_path):
        data = Path(__file__).resolve().parents[1] / "examples" / "data"
        if not (data / "lca_cl.vtp").exists():
            pytest.skip("example data not available")
        centerline = mm.read_centerline_vtp(str(data / "lca_cl.vtp"))
        path = tmp_path / "lca.obj"
        centerline_to_obj(centerline, str(path))
        lines = path.read_text().splitlines()
        n = len(centerline.points)
        assert [line.split()[0] for line in lines] == ["v"] * n + ["vn"] * n + ["l"]
        written = np.array([line.split()[1:] for line in lines[:n]], dtype=float)
        np.testing.assert_allclose(
            written, np.array(centerline.points_as_tuples()), atol=5.1e-7
        )
        assert lines[-1].split()[1:] == [str(i) for i in range(1, n + 1)]

    def test_not_a_centerline(self, tmp_path):
        with pytest.raises(TypeError):
            centerline_to_obj([1, 2, 3], str(tmp_path / "x.obj"))  # type: ignore[arg-type]
        assert list(tmp_path.iterdir()) == []

    def test_folder_that_is_not_there(self, tmp_path, capsys):
        path = tmp_path / "missing" / "x.obj"
        with pytest.raises(FileNotFoundError, match="x.obj"):
            centerline_to_obj(_small_centerline(), str(path))
        assert capsys.readouterr().out == ""
