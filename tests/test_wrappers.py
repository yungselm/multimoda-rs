# tests/test_wrappers.py
from pathlib import Path

import numpy as np
import pytest
from multimodars import (
    PyContourType,
    PyGeometry,
    from_array_single,
    from_file_single,
    from_file_singlepair,
    numpy_to_inputdata,
    to_obj,
)

_IDEALIZED = (
    Path(__file__).resolve().parents[1] / "data" / "fixtures" / "idealized_geometry"
)


def _assert_single_pullback(geometry, logs, label):
    """What ``from_*_single`` returns for the idealized pullback of 11 frames."""
    assert isinstance(geometry, PyGeometry)
    assert geometry.label == label
    assert len(geometry.frames) == 11
    # one row per frame aligned to the one before it
    assert len(logs) == 10
    assert [row[:2] for row in logs] == [(i + 1, i) for i in range(10)]
    # the search stays inside the range it was given
    assert all(abs(row[2]) <= 10.0 + 1e-9 for row in logs)


def test_array_wrapper_basic(tmp_path):
    lumen = np.genfromtxt(_IDEALIZED / "diastolic_contours.csv", delimiter=",")
    reference = np.genfromtxt(
        _IDEALIZED / "diastolic_reference_points.csv", delimiter=","
    )
    geometry, logs = from_array_single(
        input_data=numpy_to_inputdata(lumen, reference, diastole=True, label="test"),
        step_rotation_deg=1.0,
        range_rotation_deg=10.0,
        image_center=(4.5, 4.5),
        radius=0.5,
        n_points=10,
        write_obj=False,
        output_path=str(tmp_path),
    )
    _assert_single_pullback(geometry, logs, "test")
    assert list(tmp_path.iterdir()) == []


def test_file_wrapper_basic(tmp_path):
    geometry, logs = from_file_single(
        input_path=str(_IDEALIZED),
        labels=["test"],
        diastole=True,
        step_rotation_deg=1.0,
        range_rotation_deg=10.0,
        image_center=(4.5, 4.5),
        radius=0.5,
        n_points=10,
        write_obj=False,
        output_path=str(tmp_path),
    )
    _assert_single_pullback(geometry, logs, "test")
    assert list(tmp_path.iterdir()) == []


def _written(root):
    """File name -> content of everything below ``root``."""
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_no_contour_types_and_no_labels_mean_the_defaults(tmp_path):
    """``contour_types=None`` is lumen, catheter and wall; ``labels=None`` is no
    labels. Both defaults are filled in by the extension."""
    data = Path(__file__).resolve().parents[1] / "examples" / "data" / "ivus_rest"
    if not data.exists():
        pytest.skip("example data not available")
    default_types = [PyContourType.Lumen, PyContourType.Catheter, PyContourType.Wall]

    written = {}
    for name, options in (
        ("omitted", {}),
        ("none", dict(labels=None, contour_types=None)),
        ("explicit", dict(labels=[], contour_types=default_types)),
        ("lumen", dict(contour_types=[PyContourType.Lumen])),
    ):
        pair, _ = from_file_singlepair(
            input_path=str(data), output_path=str(tmp_path / name), **options
        )
        written[name] = _written(tmp_path / name)
    assert written["omitted"] == written["none"] == written["explicit"]
    assert {name.split("_")[0] for name in written["none"]} == {
        "lumen",
        "catheter",
        "wall",
    }
    assert {name.split("_")[0] for name in written["lumen"]} == {"lumen"}

    for name, options in (
        ("obj_omitted", {}),
        ("obj_none", dict(contour_types=None)),
        ("obj_explicit", dict(contour_types=default_types)),
    ):
        to_obj(pair.geom_a, str(tmp_path / name), **options)
        written[name] = _written(tmp_path / name)
    assert written["obj_omitted"] == written["obj_none"] == written["obj_explicit"]
    assert sorted(written["obj_none"]) == [
        "catheter.mtl",
        "catheter.obj",
        "lumen.mtl",
        "lumen.obj",
        "wall.mtl",
        "wall.obj",
    ]


def test_obj_names_its_material_file_without_a_folder(tmp_path):
    """The ``mtllib`` line holds the file name only, so a folder of OBJ files can
    be moved or sent on."""
    data = Path(__file__).resolve().parents[1] / "examples" / "data" / "ivus_rest"
    if not data.exists():
        pytest.skip("example data not available")
    pair, _ = from_file_singlepair(
        input_path=str(data), output_path=str(tmp_path / "pair")
    )
    to_obj(pair.geom_a, str(tmp_path / "single"))
    to_obj(pair.geom_b, str(tmp_path / "prefixed"), filename_prefix="rest")
    checked = 0
    for obj in sorted(tmp_path.rglob("*.obj")):
        lines = obj.read_text().splitlines()
        (material,) = [line for line in lines if line.startswith("mtllib ")]
        name = material[len("mtllib ") :]
        assert name == obj.with_suffix(".mtl").name
        assert (obj.parent / name).is_file()
        checked += 1
    # 2 x 3 from the pair, 3 from each to_obj
    assert checked == 12
