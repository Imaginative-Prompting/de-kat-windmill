import unittest

import model_coverage as mc


def _row(status: str, offset: float | None, node: str = "obj:foo", measured: bool = True, all_obs=None) -> dict:
    meas = None
    if measured:
        meas = {
            "offset_cm": offset,
            "measured_key": node,
            "camera": "cam-1",
            "baseline_class": "ok" if status == "present" else "model-error",
            "all_obs": all_obs or [{"camera": "cam-1", "key": node, "offset_cm": offset, "verdict": "FAIL" if status == "misplaced" else "ok"}],
        }
    return {
        "id": "test-item",
        "node": node,
        "nodes_in_glb": [node],
        "status_glb": status,
        "measured": measured,
        "measurement": meas,
    }


def _bb_gltf(gx: float, gy: float = 0.0, gz: float = 0.0) -> tuple[list[float], list[float]]:
    """glTF Y-up bounding box centered at (gx, gy, gz): +x=East, +y=Up(height), -z=North."""
    return ([gx - 0.1, gy - 0.1, gz - 0.1], [gx + 0.1, gy + 0.1, gz + 0.1])


class TestModelCoveragePrevComparison(unittest.TestCase):
    def test_gltf_yup_to_world_plan_and_height(self):
        sh = mc.bbox_shift_world(_bb_gltf(0.0, 0.0, 0.0), _bb_gltf(0.20, -0.10, -0.20))
        self.assertAlmostEqual(sh["d_east_cm"], 20.0)
        self.assertAlmostEqual(sh["d_north_cm"], 20.0)
        self.assertAlmostEqual(sh["d_height_cm"], -10.0)
        self.assertEqual(sh["plan_dir"], "NE")
        self.assertEqual(sh["plan_deg"], 45)
        self.assertIn("28.3 cm NE", mc.format_shift(sh))
        self.assertIn("-10.0 cm Z", mc.format_shift(sh))

    def test_win_misplaced_to_present(self):
        prev = _row("misplaced", 20.0)
        curr = _row("present", 5.0)
        cmp_rec = mc.compare_with_prev(curr, prev, {"obj:foo": _bb_gltf(0.0)}, {"obj:foo": _bb_gltf(0.15)})
        self.assertEqual(cmp_rec["category"], "win")
        self.assertFalse(cmp_rec["candidate"])
        self.assertIn("**WIN**", cmp_rec["cell"])

    def test_newly_measured_unmeasured_to_misplaced(self):
        prev = _row("present", None, measured=False)
        curr = _row("misplaced", 25.0)
        cmp_rec = mc.compare_with_prev(curr, prev, {"obj:foo": _bb_gltf(0.0)}, {"obj:foo": _bb_gltf(0.0)})
        self.assertEqual(cmp_rec["category"], "newly_measured")
        self.assertFalse(cmp_rec["candidate"])

    def test_false_prev_pass_when_node_unmoved_or_restacked_with_floor(self):
        prev = _row("present", 5.2)
        curr = _row("misplaced", 14.0)
        cmp_rec = mc.compare_with_prev(curr, prev, {"obj:foo": _bb_gltf(0.0)}, {"obj:foo": _bb_gltf(0.004)})
        self.assertEqual(cmp_rec["category"], "false_prev_pass")
        self.assertFalse(cmp_rec["moved"])
        self.assertFalse(cmp_rec["candidate"])

        # Re-stacked +50 cm Z with floor-0 -> still unmoved on floor -> false_prev_pass
        cmp_rs = mc.compare_with_prev(
            curr,
            prev,
            {"obj:foo": _bb_gltf(0.0, 0.0, 0.0)},
            {"obj:foo": _bb_gltf(0.0, 0.50, 0.0)},
            floor_datum_dz_cm=50.0,
        )
        self.assertEqual(cmp_rs["category"], "false_prev_pass")
        self.assertFalse(cmp_rs["moved"])
        self.assertTrue(cmp_rs["restacked_only"])
        self.assertIn("re-stacked +50.0 cm Z", cmp_rs["cell"])

    def test_moved_and_better_present_to_misplaced(self):
        prev = _row("present", 27.8)
        curr = _row("misplaced", 18.4)
        cmp_rec = mc.compare_with_prev(curr, prev, {"obj:foo": _bb_gltf(0.0)}, {"obj:foo": _bb_gltf(0.16)})
        self.assertEqual(cmp_rec["category"], "moved_better")
        self.assertTrue(cmp_rec["moved"])
        self.assertFalse(cmp_rec["candidate"])

    def test_moved_worse_is_candidate_until_same_measure_scored(self):
        prev = _row("present", 11.5)
        curr = _row("misplaced", 19.3)
        cmp_rec = mc.compare_with_prev(curr, prev, {"obj:foo": _bb_gltf(0.0)}, {"obj:foo": _bb_gltf(0.36)})
        self.assertEqual(cmp_rec["category"], "moved_worse_candidate")
        self.assertTrue(cmp_rec["candidate"])
        self.assertIn("moved, number worse: candidate", cmp_rec["cell"])
        self.assertNotIn("CONFIRMED REGRESSION", cmp_rec["cell"])

    def test_same_measure_verdict_clears_or_confirms_candidate(self):
        prev = _row("present", 9.1)
        curr = _row("misplaced", 38.7)
        cleared = mc.compare_with_prev(
            curr,
            prev,
            {"obj:foo": _bb_gltf(0.0)},
            {"obj:foo": _bb_gltf(0.20)},
            recorded_verdict={"verdict": "improved", "by": "audit-g", "note": "improved"},
        )
        self.assertEqual(cleared["same_measure_verdict"], "improved")
        self.assertIn("CLEARED (same-measure IMPROVED, audit pass G)", cleared["cell"])

        reg = mc.compare_with_prev(
            curr,
            prev,
            {"obj:foo": _bb_gltf(0.0)},
            {"obj:foo": _bb_gltf(0.20)},
            same_measure_prev_by_cam_obj={
                ("cam-1", "obj:foo"): {"offset_cm": 10.0, "verdict": "ok", "moved": {"cm": 20.0, "rigid": True}}
            },
        )
        self.assertEqual(reg["same_measure_verdict"], "regressed")
        self.assertIn("CONFIRMED REGRESSION", reg["cell"])

    def test_pack_catches_per_camera_regression_even_when_cross_release_worst_improved(self):
        # Like drive-extinguisher-1: prev worst was 19.7 (cam-A), curr worst is 15.2 (cam-B),
        # but on cam-B same-measure went 9.6 -> 15.2 (+5.6 cm rigid move)!
        prev = _row("misplaced", 19.7)
        curr = _row(
            "misplaced",
            15.2,
            all_obs=[
                {"camera": "cam-A", "key": "obj:foo", "offset_cm": 10.8, "verdict": "FAIL"},
                {"camera": "cam-B", "key": "obj:foo", "offset_cm": 15.2, "verdict": "FAIL"},
            ],
        )
        sm = {
            ("cam-A", "obj:foo"): {"offset_cm": 19.7, "verdict": "FAIL", "moved": {"cm": 8.9, "rigid": True}},
            ("cam-B", "obj:foo"): {"offset_cm": 9.6, "verdict": "ok", "moved": {"cm": 8.9, "rigid": True}},
        }
        cmp_rec = mc.compare_with_prev(
            curr, prev, {"obj:foo": _bb_gltf(0.0)}, {"obj:foo": _bb_gltf(0.089)}, same_measure_prev_by_cam_obj=sm
        )
        self.assertEqual(cmp_rec["same_measure_verdict"], "regressed")
        self.assertIn("CONFIRMED REGRESSION", cmp_rec["cell"])

    def test_still_misplaced_moved_worse_is_candidate(self):
        prev = _row("misplaced", 29.6)
        curr = _row("misplaced", 49.0)
        cmp_rec = mc.compare_with_prev(curr, prev, {"obj:foo": _bb_gltf(0.0)}, {"obj:foo": _bb_gltf(0.21)})
        self.assertEqual(cmp_rec["category"], "still_misplaced_moved_worse_candidate")
        self.assertTrue(cmp_rec["candidate"])
        self.assertIn("moved, number worse: candidate", cmp_rec["cell"])


if __name__ == "__main__":
    unittest.main()
