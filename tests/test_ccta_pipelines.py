"""The four convenience pipelines of ``multimodars.ccta`` on the example data.

``label``, ``scale``, ``stitch`` and ``create_wall_mesh`` each stand for a fixed
chain of the single steps. Every test here runs the pipeline and the chain it
stands for and expects the same dictionary: same keys in the same order, same
mesh, same point lists.

The pullback is the resting IVUS of the example data, placed at the RCA ostium.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

import multimodars as mm
from multimodars import ccta

_DATA = Path(__file__).resolve().parents[1] / "examples" / "data"
_STL = str(_DATA / "NARCO_119.stl")
_LABEL_OPTIONS = dict(
    bounding_sphere_radius_mm_rca=3.5,
    bounding_sphere_radius_mm_lca=3.5,
    range_mm_takeoff_rca=60.0,
    range_mm_takeoff_lca=40.0,
)
_SCALE_LABELS = (
    "anomalous_points",
    "rca_removed_points",
    "distal_points",
    "aorta_points",
    "proximal_points",
)


def _copy(results: dict) -> dict:
    return {
        key: (
            list(value)
            if isinstance(value, list)
            else dict(value) if isinstance(value, dict) else value
        )
        for key, value in results.items()
    }


def _assert_same(got, expected, path="results"):
    """Two results (dictionaries, meshes, lists) are equal to the last bit."""
    if isinstance(expected, trimesh.Trimesh):
        assert isinstance(got, trimesh.Trimesh), path
        assert np.array_equal(got.vertices, expected.vertices), path
        assert np.array_equal(got.faces, expected.faces), path
    elif isinstance(expected, dict):
        assert isinstance(got, dict), path
        assert list(got) == list(expected), path
        for key in expected:
            _assert_same(got[key], expected[key], f"{path}[{key!r}]")
    else:
        assert type(got) is type(expected), path
        assert got == expected, path


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    if not (_DATA / "ivus_rest").exists():
        pytest.skip("example data not available")
    tmp = tmp_path_factory.mktemp("pipelines")
    ao = mm.prepare_centerline(
        mm.load_centerline(str(_DATA / "ao_cl.vtp"), name="Aorta"), spacing_mm=1.0
    )
    rca, lca = (
        mm.prepare_centerline(
            mm.load_centerline(str(_DATA / f"{v}_cl.vtp"), name=v.upper()),
            ref_centerline=ao,
            spacing_mm=1.0,
            rm_start_mm=5.0,
        )
        for v in ("rca", "lca")
    )
    geometry = mm.label_geometry(
        _STL, ao, rca, lca, acute_takeoff_rca=True, control_plot=False, **_LABEL_OPTIONS
    )
    tree = mm.discretize_vessel_tree(
        ao, rca, lca, mm.label_branches_pair(rca, lca, _copy(geometry))
    )
    pair, _ = mm.from_file_singlepair(
        input_path=str(_DATA / "ivus_rest"),
        labels=["a", "b"],
        output_path=str(tmp / "rest"),
        write_obj=False,
    )
    aligned, _, _ = mm.align_combined(
        rca.get_branch(0),
        pair,
        *tree.rca[0].ostium,
        geometry["rca_points"],
        angle_range_deg=30.0,
        write=False,
        watertight=False,
        output_dir=str(tmp / "align"),
        align_wall_anomalous=True,
    )
    frames = list(aligned.geom_a.frames)
    labelled = ccta.label(
        _STL,
        ao,
        rca,
        lca,
        frames,
        acute_takeoff_rca=True,
        control_plot=False,
        **_LABEL_OPTIONS,
    )
    return SimpleNamespace(
        ao=ao,
        rca=rca,
        lca=lca,
        tree=tree,
        geometry=aligned.geom_a,
        frames=frames,
        labelled=labelled,
        scaled=ccta.scale(_copy(labelled), rca, ao, frames),
    )


class TestLabel:
    def test_is_the_labelling_steps_in_turn(self, case):
        ao = case.ao.orient_by_max_z()
        rca = case.rca.orient_to_reference(ao)
        lca = case.lca.orient_to_reference(ao)
        expected = mm.label_geometry(
            _STL,
            ao,
            rca,
            lca,
            acute_takeoff_rca=True,
            control_plot=False,
            **_LABEL_OPTIONS,
        )
        expected = mm.label_branches(rca, expected, vessel="rca")
        expected = mm.label_branches(lca, expected, vessel="lca")
        expected = mm.label_anomalous_region(
            centerline=rca, frames=case.frames, results=expected, branch_id=0
        )
        _assert_same(case.labelled, expected)

    def test_without_an_acute_takeoff_the_pullback_is_not_looked_at(self, case):
        results = ccta.label(_STL, case.ao, case.rca, case.lca, [], control_plot=False)
        assert "rca_branches" in results and "lca_branches" in results
        assert "anomalous_points" not in results

    def test_takes_a_mesh_and_centerline_files(self, case, capsys):
        results = ccta.label(
            trimesh.load(_STL),
            str(_DATA / "ao_cl.vtp"),
            str(_DATA / "rca_cl.vtp"),
            str(_DATA / "lca_cl.vtp"),
            case.frames,
            acute_takeoff_rca=True,
            control_plot=False,
            **_LABEL_OPTIONS,
        )
        printed = capsys.readouterr().out
        assert printed.index("Loaded Aorta centerline") < printed.index(
            "Loaded RCA centerline"
        )
        assert printed.index("Loaded RCA centerline") < printed.index(
            "Loaded LCA centerline"
        )
        assert results["anomalous_points"]

    def test_errors_of_the_steps_come_through(self, case):
        with pytest.raises(FileNotFoundError, match="Geometry file not found"):
            ccta.label(
                str(_DATA / "nothing.stl"), case.ao, case.rca, case.lca, case.frames
            )
        with pytest.raises(FileNotFoundError, match="nothing.csv not found"):
            ccta.label(_STL, case.ao, str(_DATA / "nothing.csv"), case.lca, case.frames)
        with pytest.raises(ValueError, match="requires at least one frame"):
            ccta.label(
                _STL,
                case.ao,
                case.rca,
                case.lca,
                [],
                acute_takeoff_rca=True,
                control_plot=False,
            )


class TestScale:
    def test_is_the_scaling_steps_in_turn(self, case):
        results = _copy(case.labelled)
        proximal, distal = mm.find_distal_and_proximal_scaling(
            frames=case.frames, centerline=case.rca, results=results
        )
        aortic = mm.find_aorta_scaling(
            frames=case.frames, cl_aorta=case.ao, results=results
        )
        for region, centerline, adjustment, branches in (
            (lambda r: r["distal_points"], case.rca, distal, True),
            (
                lambda r: r["aorta_points"] + r["rca_removed_points"],
                case.ao,
                aortic,
                False,
            ),
            (lambda r: r["proximal_points"], case.rca, proximal, True),
        ):
            moved = mm.scale_region_centerline_morphing(
                mesh=results["mesh"],
                region_points=region(results),
                centerline=centerline,
                radius_adjustment_mm=adjustment,
                branch_points=results["rca_branches"] if branches else None,
            )
            results = mm.sync_results_to_mesh(results, results["mesh"], moved)
        _assert_same(case.scaled, results)

    def test_leaves_the_dictionary_it_was_given(self, case):
        given = _copy(case.labelled)
        scaled = ccta.scale(given, case.rca, case.ao, case.frames)
        _assert_same(given, case.labelled)
        assert scaled["mesh"] is not given["mesh"]
        assert not np.array_equal(scaled["mesh"].vertices, given["mesh"].vertices)

    def test_other_keys_are_carried_over(self, case):
        given = _copy(case.labelled)
        given["note"] = "kept"
        scaled = ccta.scale(given, case.rca, case.ao, case.frames)
        assert scaled["note"] == "kept"
        assert list(scaled) == list(given)

    @pytest.mark.parametrize("label", _SCALE_LABELS + ("mesh",))
    def test_missing_label_is_a_key_error(self, case, label):
        given = {k: v for k, v in case.labelled.items() if k != label}
        with pytest.raises(KeyError, match=label):
            ccta.scale(given, case.rca, case.ao, case.frames)


class TestStitch:
    def test_is_removal_stitch_and_hole_fill(self, case):
        removed = mm.remove_labeled_points_from_mesh(
            _copy(case.scaled),
            ["anomalous_points", "proximal_points"],
            target_boundaries=2,
        )
        expected = mm.stitch_ccta_to_intravascular(
            case.geometry, removed["mesh"], removed, prox_start_mode="highest_z"
        )
        expected["mesh"] = mm.manual_hole_fill(expected["mesh"])
        _assert_same(ccta.stitch(_copy(case.scaled), case.geometry), expected)

    def test_with_a_tree_the_side_branches_are_reconnected(self, case):
        centerlines = {"rca": case.rca, "lca": case.lca}
        removed = mm.remove_labeled_points_from_mesh(
            _copy(case.scaled),
            ["anomalous_points", "proximal_points"],
            target_boundaries=2,
        )
        expected = mm.stitch_ccta_to_intravascular(
            case.geometry,
            removed["mesh"],
            removed,
            prox_start_mode="highest_z",
            tree=case.tree,
            centerlines=centerlines,
        )
        expected["mesh"] = mm.manual_hole_fill(expected["mesh"])
        stitched = ccta.stitch(
            _copy(case.scaled), case.geometry, tree=case.tree, centerlines=centerlines
        )
        _assert_same(stitched, expected)

    def test_leaves_the_dictionary_it_was_given(self, case):
        given = _copy(case.scaled)
        ccta.stitch(given, case.geometry)
        _assert_same(given, case.scaled)

    def test_tree_without_centerlines_is_refused_before_anything_is_removed(
        self, case, capsys
    ):
        with pytest.raises(ValueError, match="needs the vessel centerlines"):
            ccta.stitch(_copy(case.scaled), case.geometry, tree=case.tree)
        assert capsys.readouterr().out == ""

    def test_nothing_removed_leaves_no_rims_to_stitch(self, case):
        with pytest.raises(ValueError, match="proximal and a distal boundary ring"):
            ccta.stitch(_copy(case.scaled), case.geometry, region_remove=[])


class TestCreateWallMesh:
    @staticmethod
    def _chain(case, results, aortic, coronary):
        aorta = mm.manual_hole_fill(
            mm.keep_labeled_points_from_mesh(
                results, ["aorta_points", "rca_removed_points", "lca_removed_points"]
            )["mesh"]
        )
        parts = [
            mm.scale_region_centerline_morphing(
                mesh=aorta,
                region_points=[tuple(map(float, p)) for p in aorta.vertices],
                centerline=case.ao,
                radius_adjustment_mm=aortic,
            )
        ]
        for vessel, centerline in (("rca", case.rca), ("lca", case.lca)):
            kept = mm.keep_labeled_points_from_mesh(results, [f"{vessel}_points"])
            parts.append(
                mm.scale_region_centerline_morphing(
                    mesh=kept["mesh"],
                    region_points=kept[f"{vessel}_points"],
                    centerline=centerline,
                    radius_adjustment_mm=coronary,
                )
            )
        return trimesh.util.concatenate(parts)

    def test_is_three_scaled_parts_put_together(self, case):
        given = _copy(case.labelled)
        wall = ccta.create_wall_mesh(
            None,
            case.ao,
            case.rca,
            case.lca,
            given,
            aortic_scaling=1.5,
            coronary_scaling=0.4,
        )
        assert wall is given
        _assert_same(wall["mesh"], self._chain(case, case.labelled, 1.5, 0.4))
        labels = {k: v for k, v in wall.items() if k != "mesh"}
        _assert_same(labels, {k: v for k, v in case.labelled.items() if k != "mesh"})

    def test_frames_give_the_aortic_scaling_and_win_over_a_given_one(self, case):
        aortic = mm.find_aortic_wall_scaling(
            frames=case.frames, cl_aorta=case.ao, results=case.labelled
        )
        expected = self._chain(case, case.labelled, aortic, 1.0)
        for given_scaling in (None, 1.5):
            wall = ccta.create_wall_mesh(
                case.frames,
                case.ao,
                case.rca,
                case.lca,
                _copy(case.labelled),
                aortic_scaling=given_scaling,
            )
            _assert_same(wall["mesh"], expected)

    def test_needs_frames_or_a_scaling(self, case):
        given = _copy(case.labelled)
        with pytest.raises(ValueError, match="Either provide frames or aortic scaling"):
            ccta.create_wall_mesh(None, case.ao, case.rca, case.lca, given)
        assert given["mesh"] is case.labelled["mesh"]


class TestFindSharpAngles:
    def test_says_what_it_found(self, case, capsys):
        positions = mm.find_sharp_angles(case.lca, branch_id=1, cos_threshold=-0.99)
        assert positions == case.lca.find_sharp_angles(1, -0.99)
        assert len(positions) > 1
        assert capsys.readouterr().out == (
            f"Branch 1: {len(positions)} sharp angle(s) at point_index {positions}\n"
        )

    def test_default_threshold_is_a_right_angle(self, case, capsys):
        assert mm.find_sharp_angles(case.lca, 0) == case.lca.find_sharp_angles(0, 0.0)
        assert mm.find_sharp_angles(case.lca, 99) == []
        assert capsys.readouterr().out.endswith(
            "Branch 99: 0 sharp angle(s) at point_index []\n"
        )
