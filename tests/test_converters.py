# tests/test_converters.py
import warnings

import numpy as np
import pytest

import trimesh

from multimodars import (
    from_array_single,
    PyCenterline,
    PyContour,
    PyContourPoint,
    PyContourType,
    PyFrame,
    PyGeometryPair,
    PyRecord,
    PyStructure,
)
from multimodars._converters import (
    array_to_pyinputdata,
    geometry_to_frames_array,
    geometry_to_trimesh,
    numpy_to_centerline,
    numpy_to_geometry,
    numpy_to_inputdata,
    structure_to_trimesh,
    to_array,
)


def _compute_centroid(points):
    """Compute centroid from a list of PyContourPoints"""
    if not points:
        return (0.0, 0.0, 0.0)

    sum_x = sum(p.x for p in points)
    sum_y = sum(p.y for p in points)
    sum_z = sum(p.z for p in points)
    n = len(points)
    return (sum_x / n, sum_y / n, sum_z / n)


def _make_simple_contour(contour_id: int, n: int = 4, offset: float = 0.0):
    pts = [
        PyContourPoint(
            frame_index=contour_id,
            point_index=i,
            x=float(i) + offset,
            y=2.0 * float(i) + offset,
            z=3.0 * float(i) + offset,
            aortic=(i % 2 == 0),
        )
        for i in range(n)
    ]

    centroid = _compute_centroid(pts)
    return PyContour(
        id=contour_id,
        original_frame=contour_id,
        points=pts,
        centroid=centroid,
        aortic_thickness=None,
        pulmonary_thickness=None,
        kind="Lumen",
    )


def _make_simple_centerline(n: int = 5):
    pts = [
        PyContourPoint(
            frame_index=i,
            point_index=0,
            x=float(i),
            y=float(i) + 0.5,
            z=float(i) + 1.0,
            aortic=False,
        )
        for i in range(n)
    ]
    return PyCenterline.from_contour_points(pts)


def test_to_array_and_back_contour():
    c = _make_simple_contour(7, n=3, offset=1.0)
    arr = to_array(c)
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (3, 4)

    # Use the arrays directly in numpy_to_geometry
    rebuilt = numpy_to_geometry(
        lumen_arr=arr,
        catheter_arr=np.zeros((0, 4)),
        wall_arr=np.zeros((0, 4)),
        reference_arr=np.array([[7.0, 0.0, 0.0, 0.0]]),
    )

    # Check we have frames with contours
    assert len(rebuilt.frames) > 0
    frame = rebuilt.frames[0]
    assert len(frame.lumen.points) == 3
    assert frame.reference_point is not None

    pts = frame.lumen.points
    for orig, new in zip(c.points, pts):
        assert pytest.approx(orig.x) == new.x
        assert pytest.approx(orig.y) == new.y
        assert pytest.approx(orig.z) == new.z


def test_to_array_centerline_and_back():
    cl = _make_simple_centerline(n=4)
    arr = to_array(cl)
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (4, 4)

    new_cl = numpy_to_centerline(arr[:, 1:4])  # expects (N,3)
    assert isinstance(new_cl, PyCenterline)

    arr2 = to_array(new_cl)
    assert arr2.shape == arr.shape
    np.testing.assert_allclose(arr2[:, 1:4], arr[:, 1:4], rtol=1e-6, atol=0)


def test_numpy_to_centerline_numbers_points_and_marks_aortic():
    cl = numpy_to_centerline([[0, 0, 0], [1, 0, 0], [1, 2, 0]], aortic=True)
    assert [p.contour_point.frame_index for p in cl.points] == [0, 1, 2]
    assert [p.contour_point.point_index for p in cl.points] == [0, 1, 2]
    assert all(p.contour_point.aortic for p in cl.points)
    assert list(cl.branch_start_indices) == [0]
    assert cl.points[0].tangent == (1.0, 0.0, 0.0)
    assert cl.points[2].tangent == (0.0, 1.0, 0.0)
    assert not numpy_to_centerline(np.eye(3)).points[0].contour_point.aortic


def test_numpy_to_centerline_fills_missing_values_like_numpy_interp():
    rng = np.random.default_rng(0)
    full = rng.normal(size=(30, 3))
    holes = full.copy()
    holes[[0, 1, 7, 8, 9, 29], 0] = np.nan
    holes[[3, 15, 16], 1] = np.nan
    holes[12] = np.nan
    expected = holes.copy()
    idx = np.arange(len(holes))
    for col in range(3):
        valid = ~np.isnan(holes[:, col])
        expected[:, col] = np.interp(idx, idx[valid], holes[valid, col])

    cl = numpy_to_centerline(holes)
    np.testing.assert_array_equal(np.array(cl.points_as_tuples()), expected)


@pytest.mark.parametrize(
    "arr, message",
    [
        (np.zeros((5, 4)), r"Input must be a \(N,3\) array"),
        (np.zeros(3), r"Input must be a \(N,3\) array"),
        (np.zeros((0, 3)), "at least one point"),
        (np.zeros((1, 3)), "at least two points"),
        (
            np.array([[0.0, np.nan, 0.0], [1.0, np.nan, 0.0]]),
            "All values are NaN for coordinate column 1",
        ),
    ],
)
def test_numpy_to_centerline_rejects_what_gives_no_centerline(arr, message):
    with pytest.raises(ValueError, match=message):
        numpy_to_centerline(arr)


def test_to_array_and_back_geometry_roundtrip():
    # Create contours with different frame indices to test frame grouping
    c0 = _make_simple_contour(0, n=2, offset=0.0)
    c1 = _make_simple_contour(1, n=3, offset=10.0)

    # Convert to numpy arrays first
    c0_arr = to_array(c0)
    c1_arr = to_array(c1)

    # Combine into single lumen array
    lumen_arr = np.vstack([c0_arr, c1_arr])

    geom = numpy_to_geometry(
        lumen_arr=lumen_arr,
        catheter_arr=np.zeros((0, 4)),
        wall_arr=np.zeros((0, 4)),
        reference_arr=np.array([[0, 100.0, 101.0, 102.0]]),
    )

    # Convert to dictionary of arrays
    arr_dict = to_array(geom)
    assert isinstance(arr_dict, dict)
    assert "lumen" in arr_dict
    assert "reference" in arr_dict

    # Round-trip using numpy_to_geometry
    geom2 = numpy_to_geometry(
        lumen_arr=arr_dict["lumen"],
        catheter_arr=arr_dict.get("catheter", np.zeros((0, 4))),
        wall_arr=arr_dict.get("wall", np.zeros((0, 4))),
        reference_arr=arr_dict["reference"],
    )

    # Validate geometry structure
    assert len(geom2.frames) == 2  # Should have 2 frames

    # Check reference point
    ref_pt = geom2.frames[0].reference_point
    assert pytest.approx(ref_pt.x) == 100.0
    assert pytest.approx(ref_pt.y) == 101.0
    assert pytest.approx(ref_pt.z) == 102.0


def test_numpy_to_inputdata_roundtrip():
    # Build two simple contours (frames 0 and 1)
    c0 = _make_simple_contour(0, n=2, offset=0.0)
    c1 = _make_simple_contour(1, n=3, offset=10.0)

    # Convert to arrays and combine for lumen
    lumen_arr = np.vstack([to_array(c0), to_array(c1)])

    # Provide an EEM only for frame 0 and a side branch only for frame 1
    eem_arr = to_array(c0)  # only frame 0 present
    sidebranch_arr = to_array(c1)  # only frame 1 present

    # Create a structured record array: (frame, phase, m1, m2)
    rec_dtype = np.dtype([("frame", "i4"), ("phase", "U1"), ("m1", "f8"), ("m2", "f8")])
    records = np.array([(0, "D", 1.1, 2.2), (1, "S", np.nan, np.nan)], dtype=rec_dtype)

    # Reference point (global)
    reference_arr = np.array([[0, 100.0, 101.0, 102.0]])

    inp = numpy_to_inputdata(
        lumen_arr=lumen_arr,
        eem_arr=eem_arr,
        structures={"sidebranch": sidebranch_arr, "calcification": np.zeros((0, 4))},
        record=records,
        reference_points=reference_arr,
        diastole=True,
        label="test_label",
    )

    # Basic structure checks
    assert hasattr(inp, "lumen")
    assert len(inp.lumen) == 2  # two frames from lumen

    # eem present (1), calcification empty -> nothing, side branch -> one structure
    assert inp.eem is not None and len(inp.eem) == 1
    assert [(s.kind, s.points[0].frame_index, len(s)) for s in inp.structures] == [
        ("sidebranch", 1, 3)
    ]

    # Records parsed
    assert inp.record is not None
    assert len(inp.record) == 2
    # Check first record values
    r0 = inp.record[0]
    assert r0.frame == 0
    assert r0.phase in ("D", "d", "0", "D")  # accept 'D' (string) mapping variants

    # Reference point, diastole and label
    assert len(inp.reference_points) == 1
    ref = inp.reference_points[0]
    assert (ref.x, ref.y, ref.z) == pytest.approx((100.0, 101.0, 102.0))
    assert inp.diastole is True
    assert inp.label == "test_label"

    # Check that lumen contours preserved point coordinates for frame 0
    in_l0 = inp.lumen[0].points
    orig_l0 = c0.points
    assert len(in_l0) == len(orig_l0)
    for o, n in zip(orig_l0, in_l0):
        assert pytest.approx(o.x) == n.x
        assert pytest.approx(o.y) == n.y
        assert pytest.approx(o.z) == n.z


# ---------------------------------------------------------------------------
# The converters as the Rust core computes them
# ---------------------------------------------------------------------------


def _rings(frames, radius=1.0, n=8, shift=(0.0, 0.0)):
    """Rows [frame, x, y, z] of one ring of n points per frame, at z = frame."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.vstack(
        [
            np.column_stack(
                [
                    np.full(n, frame),
                    shift[0] + radius * np.cos(t),
                    shift[1] + radius * np.sin(t),
                    np.full(n, float(frame)),
                ]
            )
            for frame in frames
        ]
    )


def _point(frame, x, y, z, index=0):
    return PyContourPoint(frame, index, x, y, z, False)


class TestToArray:
    def test_contour_without_points_has_four_columns(self):
        empty = PyContour(3, 3, [], (0.0, 0.0, 0.0), None, None, "Lumen")
        arr = to_array(empty)
        assert arr.shape == (0, 4) and arr.dtype == np.float64

    def test_arrays_can_be_written_to(self):
        arr = to_array(_make_simple_contour(2))
        arr[0, 1] = 5.0
        assert arr[0, 1] == 5.0

    def test_frame_has_its_layers_reference_and_structures(self):
        lumen = _make_simple_contour(4, n=3)
        eem = _make_simple_contour(4, n=5, offset=2.0)
        frame = PyFrame(
            4,
            lumen.centroid,
            lumen,
            {"Eem": eem},
            _point(40, 1.0, 2.0, 3.0),
            [
                PyStructure("calcium", [_point(4, 0, 0, 0), _point(4, 1, 0, 0)]),
                PyStructure("lipid", []),
                PyStructure("branch", [_point(4, 2, 2, 2)], closed=False),
                PyStructure("calcium", [_point(4, 5, 5, 5)]),
            ],
        )
        result = to_array(frame)
        assert list(result) == ["lumen", "eem", "reference", "structures"]
        assert result["lumen"].shape == (3, 4)
        assert result["eem"].shape == (5, 4)
        # the reference was set on image frame 40, its row is numbered like the lumen rows
        np.testing.assert_array_equal(result["reference"], [[4, 1.0, 2.0, 3.0]])
        # contour counts the structures of the frame that have points
        structures = result["structures"]
        assert list(structures) == ["calcification", "sidebranch"]
        np.testing.assert_array_equal(
            structures["calcification"],
            [[4, 0, 0, 0, 0, 1], [4, 1, 0, 0, 0, 1], [4, 5, 5, 5, 2, 1]],
        )
        np.testing.assert_array_equal(structures["sidebranch"], [[4, 2, 2, 2, 1, 0]])

        bare = to_array(PyFrame(4, lumen.centroid, lumen, {}, None))
        assert list(bare) == ["lumen", "reference", "structures"]
        assert bare["reference"].shape == (0, 4)
        assert bare["structures"] == {}

    def test_geometry_stacks_the_frames(self):
        lumen = _rings([2, 5, 7], n=6)
        eem = _rings([5], radius=2.0, n=4)
        calcium = np.array([[5, 0, 0, 5, 0, 1], [7, 1, 1, 7, 0, 0], [5, 1, 0, 5, 0, 1]])
        geom = numpy_to_geometry(
            lumen,
            eem_arr=eem,
            reference_arr=[[7, 9.0, 9.0, 9.0]],
            structures={"calcium": calcium, "cap": [[2, 3.0, 3.0, 2.0]]},
        )
        result = to_array(geom)
        assert list(result) == [
            "lumen",
            "eem",
            "catheter",
            "wall",
            "reference",
            "structures",
        ]
        np.testing.assert_array_equal(result["lumen"], lumen)
        np.testing.assert_array_equal(result["eem"], eem)
        assert result["catheter"].shape == (0, 4) and result["wall"].shape == (0, 4)
        np.testing.assert_array_equal(result["reference"], [[7, 9.0, 9.0, 9.0]])
        # kinds in the order they come up over the frames, rows frame by frame
        assert list(result["structures"]) == ["cap", "calcification"]
        np.testing.assert_array_equal(
            result["structures"]["calcification"],
            [[5, 0, 0, 5, 0, 1], [5, 1, 0, 5, 0, 1], [7, 1, 1, 7, 0, 0]],
        )

        # the arrays build the same geometry again
        again = numpy_to_geometry(
            result["lumen"],
            result["eem"],
            result["catheter"],
            result["wall"],
            result["reference"],
            structures=result["structures"],
        )
        back = to_array(again)
        for key in ("lumen", "eem", "catheter", "wall", "reference"):
            np.testing.assert_array_equal(back[key], result[key])
        assert list(back["structures"]) == ["cap", "calcification"]

    @pytest.mark.parametrize("with_records", [False, True])
    def test_arrays_of_an_aligned_geometry_build_it_again(self, with_records):
        # The build puts the image frames 10..21 in pullback order, the last image first,
        # and numbers them from 0.
        frames = list(range(10, 22))
        angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        lumen = np.vstack(
            [
                np.column_stack(
                    [
                        np.full(32, frame),
                        4.5 + (2.6 - 0.05 * k) * np.cos(angles),
                        4.5 + (2.0 - 0.05 * k) * np.sin(angles),
                        np.full(32, float(k)),
                    ]
                )
                for k, frame in enumerate(frames)
            ]
        )
        eem = lumen.copy()
        eem[:, 1:3] = 4.5 + 1.3 * (eem[:, 1:3] - 4.5)
        calcium = np.vstack(
            [
                lumen[lumen[:, 0] == 12][[0, 3, 6, 9]],
                lumen[lumen[:, 0] == 18][[2, 5, 8]],
            ]
        )
        record = np.array(
            [(f, "D" if i % 2 == 0 else "S", 1.0, 2.0) for i, f in enumerate(frames)],
            dtype=[("frame", "i4"), ("phase", "U1"), ("m1", "f8"), ("m2", "f8")],
        )
        input_data = numpy_to_inputdata(
            lumen,
            np.array([[10, 6.5, 4.5, 0.0], [17, 6.0, 4.0, 7.0]]),
            True,
            record=record if with_records else None,
            eem_arr=eem,
            label="pullback",
            structures={"calcium": calcium},
        )
        geom, _ = from_array_single(
            input_data,
            step_rotation_deg=1.0,
            range_rotation_deg=10.0,
            n_points=0,
            smooth=False,
        )

        # every point says which frame of the geometry it is on, the reference which image
        assert [f.id for f in geom.frames] == list(range(len(geom.frames)))
        assert geom.frames[0].lumen.original_frame == 21
        for frame in geom.frames:
            points = list(frame.lumen.points)
            points += [p for c in frame.extras.values() for p in c.points]
            points += [p for s in frame.structures for p in s.points]
            assert {p.frame_index for p in points} == {frame.id}
            if frame.reference_point is not None:
                assert frame.reference_point.frame_index == frame.lumen.original_frame
        assert sum(f.reference_point is not None for f in geom.frames) == 2
        assert sum(len(f.structures) for f in geom.frames) == 2

        arrays = to_array(geom)
        on_frames = [f.id for f in geom.frames if f.reference_point is not None]
        np.testing.assert_array_equal(arrays["reference"][:, 0], on_frames)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            back = numpy_to_geometry(
                arrays["lumen"],
                arrays["eem"],
                arrays["catheter"],
                arrays["wall"],
                arrays["reference"],
                label=geom.label,
                structures=arrays["structures"],
            )

        assert len(back.frames) == len(geom.frames)
        for before, after in zip(geom.frames, back.frames):
            assert after.lumen.points_as_tuples() == before.lumen.points_as_tuples()
            assert sorted(after.extras) == sorted(before.extras)
            assert (after.reference_point is None) == (before.reference_point is None)
            assert len(after.structures) == len(before.structures)
        again = to_array(back)
        for key in ("lumen", "eem", "catheter", "wall", "reference"):
            np.testing.assert_array_equal(again[key], arrays[key])
        for kind, rows in arrays["structures"].items():
            np.testing.assert_array_equal(again["structures"][kind], rows)

    def test_geometry_pair_is_a_tuple_of_two(self):
        a = numpy_to_geometry(_rings([0, 1]), label="a")
        b = numpy_to_geometry(_rings([3, 4, 5]), label="b")
        first, second = to_array(PyGeometryPair(a, b, "pair"))
        assert first["lumen"].shape == (16, 4)
        assert second["lumen"].shape == (24, 4)
        assert second["lumen"][0, 0] == 3

    def test_input_data_has_records_as_objects(self):
        inp = numpy_to_inputdata(
            _rings([3, 4], n=4),
            np.array([3, 1.0, 0.0, 3.0]),
            diastole=False,
            record=np.array([[3, 0, 1.5, np.nan], [4, 1, np.nan, 2.5]]),
            label="phase",
            structures={"lipid": [[4, 0.5, 0.5, 4.0]]},
        )
        result = to_array(inp)
        assert list(result) == [
            "lumen",
            "eem",
            "reference",
            "diastole",
            "label",
            "records",
            "structures",
        ]
        assert result["lumen"].shape == (8, 4) and result["eem"].shape == (0, 4)
        assert result["diastole"] is False and result["label"] == "phase"
        records = result["records"]
        assert records.dtype == object and records.shape == (2, 4)
        assert list(records[0][:3]) == [3, "D", 1.5] and np.isnan(records[0][3])
        assert records[1][1] == "S" and np.isnan(records[1][2])
        np.testing.assert_array_equal(
            result["structures"]["lipid"], [[4, 0.5, 0.5, 4.0, 0, 1]]
        )
        without = to_array(numpy_to_inputdata(_rings([3]), None, True))
        assert "records" not in without and without["reference"].shape == (0, 4)

    @pytest.mark.parametrize("value", [5, None, np.zeros((2, 4)), "contour"])
    def test_other_types_are_refused(self, value):
        with pytest.raises(TypeError, match="Unsupported type for to_array: <class"):
            to_array(value)

    def test_frames_array_has_one_entry_per_frame(self):
        geom = numpy_to_geometry(
            _rings([2, 5], n=6),
            wall_arr=_rings([5], radius=3.0, n=4),
            reference_arr=[[2, 1.0, 0.0, 2.0]],
        )
        result = geometry_to_frames_array(geom)
        assert list(result) == ["2", "5"]
        assert list(result["2"]) == ["lumen", "reference"]
        assert list(result["5"]) == ["lumen", "wall", "reference"]
        assert result["5"]["wall"].shape == (4, 4)
        np.testing.assert_array_equal(result["2"]["reference"], [[2, 1.0, 0.0, 2.0]])
        assert result["5"]["reference"].shape == (0, 4)


class TestNumpyToInputdata:
    def test_frames_are_sorted_and_centroids_are_numpy_means(self):
        rng = np.random.default_rng(1)
        lumen = np.vstack(
            [
                np.column_stack([np.full(n, frame), rng.normal(size=(n, 3)) * 7 + 40])
                for frame, n in ((9, 500), (2, 7), (4, 129), (3, 1))
            ]
        )
        lumen = lumen[rng.permutation(len(lumen))]
        inp = numpy_to_inputdata(lumen, None, True)
        assert [c.id for c in inp.lumen] == [2, 3, 4, 9]
        assert [c.original_frame for c in inp.lumen] == [2, 3, 4, 9]
        assert all(c.kind == "Lumen" for c in inp.lumen)
        for contour in inp.lumen:
            rows = lumen[lumen[:, 0] == contour.id]
            # in the order of the rows, numbered from 0
            np.testing.assert_array_equal(to_array(contour), rows)
            assert [p.point_index for p in contour.points] == list(range(len(rows)))
            # to the last bit
            assert contour.centroid == tuple(
                float(np.mean(rows[:, k])) for k in (1, 2, 3)
            )
        assert inp.eem is None and inp.record is None
        assert inp.reference_points == [] and inp.structures == []
        assert inp.label == "" and inp.master_reference is None

    def test_eem_only_on_frames_with_lumen(self):
        inp = numpy_to_inputdata(
            _rings([1, 2]),
            None,
            diastole=0,
            eem_arr=_rings([2, 3], radius=2.0),
            label=None,
            master_reference=2,
        )
        assert [c.id for c in inp.eem] == [2]
        assert inp.eem[0].kind == "Eem"
        assert inp.diastole is False and inp.label == "" and inp.master_reference == 2

    def test_rows_may_come_in_other_forms(self):
        one = numpy_to_inputdata(np.array([3.0, 1.0, 2.0, 3.0]), None, True)
        assert len(one.lumen) == 1 and one.lumen[0].centroid == (1.0, 2.0, 3.0)
        listed = numpy_to_inputdata(
            [[3, 1, 2, 3], [3.9, 2, 3, 4], [4, 0, 0, 0]], None, True
        )
        assert [(c.id, len(c.points)) for c in listed.lumen] == [(3, 2), (4, 1)]
        fields = np.array(
            [(3, 1.0, 2.0, 3.0), (3, 2.0, 3.0, 4.0)],
            dtype=[("f", "i4"), ("x", "f8"), ("y", "f8"), ("z", "f8")],
        )
        structured = numpy_to_inputdata(fields, None, True)
        assert structured.lumen[0].centroid == (1.5, 2.5, 3.5)

    def test_reference_points(self):
        lumen = _rings([10, 13])
        inp = numpy_to_inputdata(
            lumen, [[10, 6.5, 4.5, 0.0, 0.0], [13, 6.0, 4.0, 3.0, 1.0]], True
        )
        assert [(p.frame_index, p.x, p.y, p.z) for p in inp.reference_points] == [
            (10, 6.5, 4.5, 0.0),
            (13, 6.0, 4.0, 3.0),
        ]
        assert numpy_to_inputdata(lumen, np.zeros((0, 4)), True).reference_points == []
        with pytest.raises(ValueError, match=r"got shape \(1, 3\)"):
            numpy_to_inputdata(lumen, [[1.0, 2.0, 3.0]], True)
        with pytest.raises(ValueError, match="at most one reference point per frame"):
            numpy_to_inputdata(lumen, [[10, 1, 2, 3], [10.4, 2, 3, 4]], True)

    @pytest.mark.parametrize(
        "record, expected",
        [
            (
                np.array(
                    [[10, 0, 1.5, 2.5], [11, 1, np.nan, 3.5], [12, 2, 7.0, np.nan]]
                ),
                [(10, "D", 1.5, 2.5), (11, "S", None, 3.5), (12, "S", 7.0, None)],
            ),
            (np.array([10, 1, 2.0, 3.0]), [(10, "S", 2.0, 3.0)]),
            (
                np.array([[10, 1], [11, 0]]),
                [(10, "S", None, None), (11, "D", None, None)],
            ),
            (
                np.array(
                    [[10, "D", 1.5, None], [11, b"S", "2.5", "x"], [12, 0, np.nan, 3]],
                    dtype=object,
                ),
                [(10, "D", 1.5, None), (11, "S", 2.5, None), (12, "D", None, 3.0)],
            ),
            (
                np.array(
                    [(10, "D", 1.1, 2.2), (11, "S", np.nan, 3.0)],
                    dtype=[
                        ("frame", "i4"),
                        ("phase", "U1"),
                        ("m1", "f8"),
                        ("m2", "f8"),
                    ],
                ),
                [(10, "D", 1.1, 2.2), (11, "S", None, 3.0)],
            ),
            (np.zeros((0, 4)), None),
            (None, None),
        ],
    )
    def test_records(self, record, expected):
        inp = numpy_to_inputdata(_rings([10, 11, 12]), None, True, record=record)
        if expected is None:
            assert inp.record is None
        else:
            found = [
                (r.frame, r.phase, r.measurement_1, r.measurement_2) for r in inp.record
            ]
            assert found == expected

    def test_structures_are_grouped_by_frame_and_contour(self):
        inp = numpy_to_inputdata(
            _rings([11, 12]),
            None,
            True,
            structures={
                "lipid": np.array([11, 1.0, 2.0, 1.0]),
                "none": np.zeros((0, 4)),
                "calcium": [
                    [11, 1, 2, 1, 2, 0],
                    [11, 2, 2, 1, 2, 1],
                    [12, 0, 0, 2, 0.9, 7],
                ],
            },
        )
        assert [(s.kind, s.closed, len(s)) for s in inp.structures] == [
            ("lipid", True, 1),
            ("calcification", False, 2),
            ("calcification", True, 1),
        ]
        assert [p.point_index for p in inp.structures[1].points] == [0, 1]
        assert (
            numpy_to_inputdata(_rings([1]), None, True, structures={}).structures == []
        )

    @pytest.mark.parametrize(
        "kwargs, error, message",
        [
            (dict(lumen_arr=np.zeros((0, 4))), ValueError, "lumen_arr cannot be empty"),
            (dict(lumen_arr=None), ValueError, "lumen_arr cannot be empty"),
            (
                dict(lumen_arr=np.zeros((5, 3))),
                ValueError,
                r"lumen_arr must have rows \[frame_index, x, y, z\], got shape \(5, 3\)",
            ),
            (
                dict(lumen_arr=np.zeros((5, 4)), eem_arr=np.zeros((2, 5))),
                ValueError,
                r"eem_arr must have rows \[frame_index, x, y, z\], got shape \(2, 5\)",
            ),
            (
                dict(lumen_arr=np.zeros((2, 2, 4))),
                ValueError,
                r"lumen_arr must have rows of numbers, got shape \(2, 2, 4\)",
            ),
            (
                dict(lumen_arr=[[np.nan, 1, 2, 3]]),
                ValueError,
                "cannot convert float NaN to integer",
            ),
            (dict(lumen_arr=[[-1.0, 1, 2, 3]]), OverflowError, "out of range"),
            (
                dict(
                    lumen_arr=np.zeros((5, 4)), structures={"lipid": np.zeros((3, 5))}
                ),
                ValueError,
                r"structures\['lipid'\] must have rows .* got shape \(3, 5\)",
            ),
            (
                dict(lumen_arr=np.zeros((5, 4)), structures={3: np.zeros((3, 4))}),
                TypeError,
                "structures keys must be kind names, got 3",
            ),
        ],
    )
    def test_what_is_refused(self, kwargs, error, message):
        with pytest.raises(error, match=message):
            numpy_to_inputdata(reference_points=None, diastole=True, **kwargs)

    def test_reference_rows_are_checked_before_the_lumen(self):
        with pytest.raises(ValueError, match="reference rows must be"):
            numpy_to_inputdata(np.zeros((0, 4)), [[1.0, 2.0, 3.0]], True)


class TestNumpyToGeometry:
    def test_frames_with_lumen_get_what_is_on_their_frame(self):
        lumen = np.array(
            [[5, 0, 0, 0], [5, 1, 0, 0], [2, 0, 0, 1], [2, 1, 0, 1], [5, 0, 1, 0]],
            dtype=float,
        )
        with pytest.warns(UserWarning) as caught:
            geom = numpy_to_geometry(
                lumen,
                eem_arr=[[2, 3, 3, 3]],
                catheter_arr=[[5, 4, 4, 4]],
                wall_arr=[[2, 9, 9, 9], [7, 1, 1, 1]],
                reference_arr=[[2, 1, 1, 1], [7, 0, 0, 0], [9, 0, 0, 0]],
                label="rows",
                structures={
                    "lipid": [[9, 1, 1, 1], [8, 1, 1, 1], [8, 2, 2, 2]],
                    "calcium": [[2, 0, 0, 0]],
                },
                master_reference=2,
            )
        assert [str(w.message) for w in caught] == [
            "dropped 2 structure(s) whose frame has no lumen rows",
            "dropped reference point(s) on frame(s) [7, 9] without lumen rows",
        ]
        assert [f.id for f in geom.frames] == [2, 5]
        assert (geom.label, geom.master_reference) == ("rows", 2)
        first, second = geom.frames
        assert sorted(first.extras) == ["Eem", "Wall"]
        assert sorted(second.extras) == ["Catheter"]
        assert first.extras["Wall"].kind == "Wall" and first.extras["Wall"].id == 2
        assert first.centroid == first.lumen.centroid == (0.5, 0.0, 1.0)
        assert second.lumen.centroid == tuple(
            float(np.mean(lumen[[0, 1, 4], k])) for k in (1, 2, 3)
        )
        assert [p.point_index for p in second.lumen.points] == [0, 1, 2]
        assert first.reference_point.frame_index == 2
        assert second.reference_point is None
        assert [s.kind for s in first.structures] == ["calcification"]
        assert second.structures == []

    def test_master_reference_must_be_a_reference_frame(self):
        lumen = _rings([1, 2])
        with pytest.raises(
            ValueError,
            match=r"no reference point on original frame 2 in 'g', references are on \[1\]",
        ):
            numpy_to_geometry(
                lumen, reference_arr=[[1, 0, 0, 0]], label="g", master_reference=2
            )
        with pytest.raises(ValueError, match=r"references are on \[\]"):
            numpy_to_geometry(lumen, master_reference=1)

    def test_one_row_is_one_frame(self):
        geom = numpy_to_geometry(np.array([3.0, 1.0, 2.0, 3.0]))
        assert len(geom.frames) == 1 and geom.frames[0].id == 3
        assert geom.frames[0].lumen.centroid == (1.0, 2.0, 3.0)

    @pytest.mark.parametrize(
        "kwargs, error, message",
        [
            (dict(lumen_arr=np.zeros((0, 4))), ValueError, "lumen_arr cannot be empty"),
            (
                dict(lumen_arr=np.zeros((5, 3))),
                ValueError,
                r"lumen_arr must have rows \[frame_index, x, y, z\], got shape \(5, 3\)",
            ),
            (
                dict(lumen_arr=np.zeros((5, 4)), wall_arr=np.zeros((2, 6))),
                ValueError,
                r"wall_arr must have rows \[frame_index, x, y, z\], got shape \(2, 6\)",
            ),
            (
                dict(
                    lumen_arr=np.zeros((5, 4)),
                    reference_arr=[[0, 1, 1, 1], [0, 2, 2, 2]],
                ),
                ValueError,
                "at most one reference point per frame",
            ),
            (
                dict(
                    lumen_arr=np.zeros((5, 4)), structures={"lipid": np.zeros((2, 3))}
                ),
                ValueError,
                r"structures\['lipid'\] must have rows",
            ),
            (dict(lumen_arr=np.zeros((5, 4)), label=None), TypeError, "str"),
        ],
    )
    def test_what_is_refused(self, kwargs, error, message):
        with pytest.raises(error, match=message):
            numpy_to_geometry(**kwargs)


class TestArrayToPyinputdata:
    def test_arrays(self):
        lumen = _rings([4, 2], n=5)
        wide = np.column_stack([lumen, np.full(len(lumen), 99.0)])
        inp = array_to_pyinputdata(
            wide,
            _rings([2], radius=2.0),
            [[2, "D", 1.0, None], (4, "S")],
            [2, 1.0, 0.0, 2.0],
            diastole=False,
            label="a",
            structures={"lipid": [[4, 0.5, 0.5, 4.0]]},
        )
        assert [c.id for c in inp.lumen] == [2, 4]
        assert [c.id for c in inp.eem] == [2] and inp.eem[0].kind == "Eem"
        rows = lumen[lumen[:, 0] == 4]
        # the points are added one after the other
        expected = tuple(sum(rows[1:, k].tolist(), rows[0, k]) / 5 for k in (1, 2, 3))
        assert inp.lumen[1].centroid == expected
        assert [
            (r.frame, r.phase, r.measurement_1, r.measurement_2) for r in inp.record
        ] == [
            (2, "D", 1.0, None),
            (4, "S", None, None),
        ]
        assert [p.frame_index for p in inp.reference_points] == [2]
        assert inp.diastole is False and inp.label == "a"
        assert [s.kind for s in inp.structures] == ["lipid"]

    def test_objects_are_taken_as_they_are(self):
        contours = [_make_simple_contour(0), _make_simple_contour(1, n=3)]
        records = [PyRecord(1, "D", None, 2.0)]
        inp = array_to_pyinputdata(contours, None, records)
        assert [(c.id, len(c.points)) for c in inp.lumen] == [(0, 4), (1, 3)]
        assert inp.eem is None
        assert [(r.frame, r.phase, r.measurement_2) for r in inp.record] == [
            (1, "D", 2.0)
        ]

    def test_nothing_gives_an_empty_input(self):
        inp = array_to_pyinputdata()
        assert inp.lumen == [] and inp.eem is None and inp.record is None
        assert inp.reference_points == [] and inp.structures == []
        assert inp.diastole is True and inp.label == ""
        assert array_to_pyinputdata([], [], [], []).record == []
        one = array_to_pyinputdata(np.array([3.0, 1.0, 2.0, 3.0]))
        assert [(c.id, c.centroid) for c in one.lumen] == [(3, (1.0, 2.0, 3.0))]

    def test_structured_records_by_field(self):
        lumen = _rings([10, 11])
        short = np.array(
            [(10, "D", 1.1, 2.2), (11, "S", 0.0, 3.0)],
            dtype=[("frame", "i4"), ("phase", "U1"), ("m1", "f8"), ("m2", "f8")],
        )
        named = short.astype(
            [
                ("Frame", "i4"),
                ("PHASE", "U1"),
                ("measurement_1", "f8"),
                ("measurement_2", "f8"),
            ]
        )
        named.dtype.names = ("frame", "PHASE", "measurement_1", "measurement_2")
        for records in (short, named):
            inp = array_to_pyinputdata(lumen, records=records)
            found = [
                (r.frame, r.phase, r.measurement_1, r.measurement_2) for r in inp.record
            ]
            assert found == [(10, "D", 1.1, 2.2), (11, "S", 0.0, 3.0)]
        bare = np.array(
            [(10, "D"), (11, "S")], dtype=[("frame", "i4"), ("phase", "U1")]
        )
        assert [
            r.measurement_1 for r in array_to_pyinputdata(lumen, records=bare).record
        ] == [
            None,
            None,
        ]

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            (dict(lumen=np.zeros(5)), r"layer 1D array must have length 4, got \(5,\)"),
            (
                dict(lumen=np.zeros((4, 3))),
                r"layer must be \(N,4\)-like, got shape \(4, 3\)",
            ),
            (dict(records="nope"), "Unsupported records format"),
            (
                dict(records=np.array([(1.0,)], dtype=[("x", "f8")])),
                "Structured records must contain 'frame' and 'phase'",
            ),
            (dict(reference=[[1, 2, 3]]), "reference rows must be"),
        ],
    )
    def test_what_is_refused(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            array_to_pyinputdata(**kwargs)


class TestGeometryToTrimesh:
    def test_tube_of_the_lumen_faces_outwards(self):
        n = 12
        geom = numpy_to_geometry(
            _rings([0, 1, 3], n=n), eem_arr=_rings([1, 3], radius=2.0, n=n)
        )
        mesh = geometry_to_trimesh(geom)
        assert isinstance(mesh, trimesh.Trimesh)
        assert mesh.vertices.shape == (3 * n, 3) and mesh.faces.shape == (4 * n, 3)
        np.testing.assert_array_equal(mesh.vertices, to_array(geom)["lumen"][:, 1:])
        np.testing.assert_array_equal(mesh.faces[:2], [[0, 1, n], [1, n + 1, n]])
        assert mesh.is_winding_consistent
        outwards = mesh.triangles_center * [1, 1, 0]
        assert (np.einsum("ij,ij->i", mesh.face_normals, outwards) > 0).all()

        # the same surface whichever way the contours run
        flipped = numpy_to_geometry(_rings([0, 1, 3], n=n)[::-1].copy())
        other = geometry_to_trimesh(flipped, PyContourType.Lumen)
        outwards = other.triangles_center * [1, 1, 0]
        assert (np.einsum("ij,ij->i", other.face_normals, outwards) > 0).all()

        eem = geometry_to_trimesh(geom, PyContourType.Eem)
        assert eem.vertices.shape == (2 * n, 3) and eem.faces.shape == (2 * n, 3)

    def test_what_gives_no_tube(self):
        geom = numpy_to_geometry(_rings([0, 1]))
        with pytest.raises(ValueError, match="Need at least two contours"):
            geometry_to_trimesh(geom, PyContourType.Wall)
        with pytest.raises(ValueError, match="Need at least two contours"):
            geometry_to_trimesh(numpy_to_geometry(_rings([0])))
        uneven = numpy_to_geometry(np.vstack([_rings([0], n=6), _rings([1], n=5)]))
        with pytest.raises(ValueError, match="differ in their number of points"):
            geometry_to_trimesh(uneven)


class TestStructureToTrimesh:
    def _geometry(self, **structures):
        return numpy_to_geometry(_rings([0, 1, 2], radius=3.0), structures=structures)

    def test_hull_is_that_of_qhull(self):
        rng = np.random.default_rng(5)
        cloud = rng.normal(size=(600, 3)) * [1.0, 0.6, 0.3] + [40.0, -20.0, 1.0]
        frames = rng.integers(0, 3, size=len(cloud))
        geom = self._geometry(lipid=np.column_stack([frames, cloud]))
        (mesh,) = structure_to_trimesh(geom, "lipid", link_distance=50.0)
        assert mesh.is_watertight and mesh.is_winding_consistent
        # to_array has the points frame by frame, the order the hull keeps
        pooled = to_array(geom)["structures"]["lipid"][:, 1:4]
        expected = trimesh.convex.convex_hull(pooled)
        np.testing.assert_array_equal(mesh.vertices, expected.vertices)
        assert mesh.faces.shape == expected.faces.shape
        assert mesh.volume == pytest.approx(expected.volume, rel=1e-12)

    def test_points_inside_a_flat_side_are_no_corners(self):
        rng = np.random.default_rng(6)
        clouds = []
        for frame in (0, 2):
            r, a = np.sqrt(rng.random(300)), rng.random(300) * 2 * np.pi
            xy = np.column_stack([r * np.cos(a), r * np.sin(a)])
            clouds.append(
                np.column_stack([np.full(300, frame), xy, np.full(300, frame)])
            )
        geom = self._geometry(calcium=np.vstack(clouds))
        (mesh,) = structure_to_trimesh(geom, "calcification", link_distance=5.0)
        assert mesh.is_watertight and mesh.volume > 0
        expected = trimesh.convex.convex_hull(np.vstack(clouds)[:, 1:])
        np.testing.assert_array_equal(mesh.vertices, expected.vertices)
        assert len(mesh.vertices) < 100

    def test_clusters_follow_the_link_distance(self):
        near = _rings([0, 1], n=12)
        far = _rings([1, 2], n=12, shift=(10.0, 0.0))
        geom = self._geometry(calcium=np.vstack([near, far]), lipid=_rings([1], n=9))
        meshes = structure_to_trimesh(geom, "calcium")
        assert [(len(m.vertices), len(m.faces)) for m in meshes] == [(24, 44), (24, 44)]
        assert [round(float(m.centroid[0]), 6) for m in meshes] == [0.0, 10.0]
        assert all(m.is_watertight for m in meshes)
        assert len(structure_to_trimesh(geom, "calcium", link_distance=20.0)) == 1
        assert structure_to_trimesh(geom, "calcium", link_distance=0.2) == []
        # one flat ring, and a kind that is not there
        assert structure_to_trimesh(geom, "lipid", link_distance=5.0) == []
        assert structure_to_trimesh(geom, "macrophage") == []

    @pytest.mark.parametrize("kind", ["sidebranch", "branch"])
    def test_side_branches_are_not_meshed(self, kind):
        with pytest.raises(ValueError, match="side branches are not meshed"):
            structure_to_trimesh(self._geometry(), kind)
