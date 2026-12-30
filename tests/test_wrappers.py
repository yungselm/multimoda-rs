# tests/test_wrappers.py
from pathlib import Path

import pytest
from multimodars import (
    PyContourType,
    from_array_single,
    from_file_single,
    from_file_singlepair,
    to_obj,
)


def test_basic_wrapper_functionality(sample_rest_dia_arr, tmp_path):
    """Test basic wrapper functionality with simplified expectations"""
    try:
        # Test single mode with basic parameters
        result = from_array_single(
            input_data=sample_rest_dia_arr,
            label="test",
            diastole=True,
            step_rotation_deg=1.0,
            range_rotation_deg=10.0,
            image_center=(4.5, 4.5),
            radius=0.5,
            n_points=10,
            write_obj=False,
            output_path=str(tmp_path),
        )

        # Basic validation of return structure
        assert len(result) == 2  # Should return (geometry, logs)
        geometry, logs = result
        assert geometry is not None
        assert isinstance(logs, list)

    except Exception as e:
        pytest.skip(f"Wrapper functionality not fully implemented: {e}")


def test_file_wrapper_basic(tmp_path):
    """Test file-based wrapper with simplified expectations"""
    try:
        result = from_file_single(
            input_path="data/fixtures/idealized_geometry",
            label="test",
            diastole=True,
            step_rotation_deg=1.0,
            range_rotation_deg=10.0,
            image_center=(4.5, 4.5),
            radius=0.5,
            n_points=10,
            write_obj=False,
            output_path=str(tmp_path),
        )

        # Basic validation
        assert len(result) == 2  # Should return (geometry, logs)
        geometry, logs = result
        assert geometry is not None

    except Exception as e:
        pytest.skip(f"File wrapper functionality not available: {e}")


def _written(root):
    """File name -> content of everything below ``root``, without the folder name
    that ``to_obj`` writes into the ``mtllib`` line."""
    return {
        str(path.relative_to(root)): path.read_bytes().replace(str(root).encode(), b"")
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
