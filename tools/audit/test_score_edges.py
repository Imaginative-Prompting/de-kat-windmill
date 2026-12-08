"""Synthetic projection, depth ownership, lens resize and centimetre regression."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from orientation import oriented_distances
from diagnose import diagnose
from score_edges import architectural_edges, build_object_summary, crossover_distance_m, decode, frame_score, raster, summarize_objects


def quad(left, right, bottom, top, z):
    a, b, c, d = ([left, bottom, z], [right, bottom, z], [right, top, z], [left, top, z])
    return [[a, b, c], [a, c, d]]


class Reprojection(unittest.TestCase):
    def test_visible_wall(self):
        tri = np.array(quad(-1, 1, -1, 1, 4), dtype=np.float64)
        own = np.array([1, 1], np.int32)
        normals = np.array([[0, 0, 1], [0, 0, 1]], np.float32)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "frame.png"
            c = dict(
                id="test",
                width=320,
                height=240,
                f_mm=22.5,
                path=str(path),
                frame_file=path.name,
                pos=[0, 0, 0],
                basis=np.eye(3).tolist(),
            )
            for shift in [0, 20]:
                im = np.zeros((240, 320, 3), np.uint8)
                cv2.rectangle(im, (110 + shift, 70), (210 + shift, 170), (230, 230, 230), -1)
                cv2.imwrite(str(path), im)
                r, _ = frame_score(c, (tri, own, normals), ["wall"], {})
                m = r["objects"]["wall"]
                if not shift:
                    self.assertLess(m["p90_px"], 1.1)
                    self.assertEqual(r["verdict"], "pass")
                else:
                    self.assertAlmostEqual(m["p90_px"], shift, delta=1.1)
                    self.assertAlmostEqual(m["p90_cm"], shift * 4 * 100 / 200, delta=2.3)
                    self.assertEqual(r["verdict"], "fail")
            c.update(width=640, height=480)
            _, K, _ = decode(c, {})
            self.assertEqual(K[0, 0], 200)

    def test_orientation_boundary_and_texture_rejection(self):
        q = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        p = np.array([[0.0, 0.0], [6.0, 8.0], [3.0, 4.0], [1.0, 1.0]])
        # A horizontal plank precisely at the query cannot stand in for a vertical corner.
        d, missing = oriented_distances(
            q, np.array([90.0, 0.2, 49.0]), p, np.array([0.0, 75.0, 74.9, 179.0]), 100.0
        )
        np.testing.assert_allclose(d, [10, 0, 100])
        self.assertEqual(missing.tolist(), [False, False, True])

    def test_diagnosis_requires_distinct_exposures(self):
        def frame(i, angle, a, b):
            u = np.deg2rad(angle)

            def obj(v):
                return {
                    "verdict": v,
                    "view_direction": [np.cos(u), np.sin(u), 0],
                    "p90_px": 30,
                    "p90_cm": 12,
                }

            return {
                "frame": i,
                "camera": str(i),
                "time_s": i,
                "objects": {"wall": obj(a), "door": obj(b)},
            }

        seq = [frame(0, 0, "fail", "fail"), frame(1, 10, "pass", "pass")]
        self.assertEqual([r["frame"] for r in diagnose(seq)["pose_suspects"]], [0])
        seq = [frame(i, angle, "fail", "pass") for i, angle in [(0, 0), (1, 30), (2, 60)]]
        self.assertEqual([r["object"] for r in diagnose(seq)["geometry_suspects"]], ["wall"])
        self.assertFalse(diagnose([seq[0], seq[0], seq[1]])["geometry_suspects"])

    def test_foreground_occluder_does_not_create_a_wall_edge(self):
        tri = np.asarray(quad(-1, 1, -1, 1, 4) + quad(-0.2, 0.2, -1, 1, 2))
        depth, face = raster(tri, 200, 160, 100.0, 100.0, 100.0, 80.0)
        mask = architectural_edges(
            face,
            depth,
            np.array([1, 1, 0, 0], np.int32),
            np.tile(np.array([0, 0, 1], np.float32), (4, 1)),
            100.0,
        )
        self.assertFalse(np.any(mask[60:100, 87:114]))
        self.assertTrue(np.any(mask[60:100, 74:77]))
        self.assertEqual(depth[80, 100], 2.0)

    def test_crossover_px_gate_and_legacy_flag(self):
        # At z=1.0 m with fx=200 (limit_px=12*240/1080=2.667 -> d*=7.5 m),
        # a 10 px shift is 5.0 cm (<= 10 cm) yet > 2.667 px (45 px at 1080p).
        tri = np.array(quad(-0.5, 0.5, -0.5, 0.5, 1.0), dtype=np.float64)
        own = np.array([1, 1], np.int32)
        normals = np.array([[0, 0, 1], [0, 0, 1]], np.float32)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "frame.png"
            im = np.zeros((240, 320, 3), np.uint8)
            cv2.rectangle(im, (70, 20), (270, 220), (230, 230, 230), -1)  # shifted +10 px east
            cv2.imwrite(str(path), im)
            c = dict(
                id="close",
                width=320,
                height=240,
                f_mm=22.5,
                path=str(path),
                frame_file=path.name,
                pos=[0, 0, 0],
                basis=np.eye(3).tolist(),
            )
            r_new, _ = frame_score(c, (tri, own, normals), ["wall"], {}, legacy_px_gate=False)
            m_new = r_new["objects"]["wall"]
            self.assertAlmostEqual(r_new["crossover_distance_m"], crossover_distance_m(200.0, 12.0 * 240 / 1080), places=3)
            self.assertLessEqual(m_new["p90_cm"], 10.0)
            self.assertGreater(m_new["p90_px_1080"], 12.0)
            self.assertFalse(m_new["px_gated"])
            self.assertEqual(m_new["verdict"], "pass")
            self.assertEqual(m_new["legacy_verdict"], "fail")
            self.assertEqual(r_new["verdict"], "pass")
            self.assertEqual(r_new["legacy_verdict"], "fail")

            r_leg, _ = frame_score(c, (tri, own, normals), ["wall"], {}, legacy_px_gate=True)
            self.assertTrue(r_leg["objects"]["wall"]["px_gated"])
            self.assertEqual(r_leg["objects"]["wall"]["verdict"], "fail")
            self.assertEqual(r_leg["verdict"], "fail")

    def test_object_median_pass_and_share_le_10cm(self):
        def mk(i, cm, px1080, depth_m=2.0):
            return {
                "camera": f"c{i}",
                "image_size": [1920, 1080],
                "p90_threshold_px": 12.0,
                "crossover_distance_m": 6.96,
                "objects": {
                    "wall": {
                        "verdict": "pass" if cm <= 10.0 else "fail",
                        "legacy_verdict": "pass" if (cm <= 10.0 and px1080 <= 12.0) else "fail",
                        "p50_cm": cm * 0.5,
                        "p90_cm": cm,
                        "p50_px": px1080 * 0.5,
                        "p90_px": px1080,
                        "p50_px_1080": px1080 * 0.5,
                        "p90_px_1080": px1080,
                        "median_depth_m": depth_m,
                        "px_gated": depth_m >= 6.96,
                    }
                },
            }

        frames = [mk(0, 5.0, 22.0), mk(1, 8.0, 30.0), mk(2, 14.0, 45.0)]
        objs, d_star = summarize_objects(["wall"], frames, legacy_px_gate=False)
        self.assertAlmostEqual(d_star, 6.96, places=2)
        w = objs["wall"]
        self.assertEqual(w["verdict"], "pass")
        self.assertEqual(w["legacy_verdict"], "fail")
        self.assertEqual(w["frames_le_10cm"], 2)
        self.assertAlmostEqual(w["share_le_10cm"], 0.6667, places=4)
        self.assertAlmostEqual(w["median_p90_cm"], 8.0, places=3)

        objs_leg, _ = summarize_objects(["wall"], frames, legacy_px_gate=True)
        self.assertEqual(objs_leg["wall"]["verdict"], "fail")

        # Verify p50 >= 10 cm (geometry) vs p50 < 10 cm with p90 tail (clutter/occlusion/noise) grouping
        def mk_multi(i):
            return {
                "camera": f"c{i}",
                "image_size": [1920, 1080],
                "p90_threshold_px": 12.0,
                "crossover_distance_m": 6.96,
                "objects": {
                    "ok_wall": {
                        "verdict": "pass", "legacy_verdict": "pass",
                        "p50_cm": 3.0, "p90_cm": 7.0, "p50_px": 6.0, "p90_px": 14.0,
                        "p50_px_1080": 6.0, "p90_px_1080": 14.0, "median_depth_m": 3.0, "px_gated": False,
                    },
                    "tail_wall": {
                        "verdict": "fail", "legacy_verdict": "fail",
                        "p50_cm": 5.5, "p90_cm": 18.0, "p50_px": 12.0, "p90_px": 40.0,
                        "p50_px_1080": 12.0, "p90_px_1080": 40.0, "median_depth_m": 3.0, "px_gated": False,
                    },
                    "geom_wall": {
                        "verdict": "fail", "legacy_verdict": "fail",
                        "p50_cm": 15.0, "p90_cm": 35.0, "p50_px": 30.0, "p90_px": 70.0,
                        "p50_px_1080": 30.0, "p90_px_1080": 70.0, "median_depth_m": 3.0, "px_gated": False,
                    },
                },
            }

        objs2, _ = summarize_objects(["ok_wall", "tail_wall", "geom_wall", "unseen"], [mk_multi(0)], legacy_px_gate=False)
        self.assertIsNone(objs2["ok_wall"]["failure_class"])
        self.assertEqual(objs2["tail_wall"]["failure_class"], "tail")
        self.assertEqual(objs2["geom_wall"]["failure_class"], "geometry")
        summary = build_object_summary(objs2)
        self.assertEqual(
            summary["counts"],
            {"pass": 1, "fail_geometry_p50_ge_10cm": 1, "fail_tail_p50_lt_10cm": 1, "unscored": 1},
        )
        self.assertEqual([r["object"] for r in summary["fail_geometry_p50_ge_10cm"]], ["geom_wall"])
        self.assertEqual([r["object"] for r in summary["fail_tail_p50_lt_10cm"]], ["tail_wall"])

    def test_person_mask_and_blur_filter_dual_report(self):
        # Wall quad at z=4.0 m; add a bright foreground "visitor" stripe occluding its right half.
        # Unmasked fails due to the visitor; masked excludes both visitor Canny edges and occluded wall edges -> passes!
        tri = np.array(quad(-1, 1, -1, 1, 4), dtype=np.float64)
        own = np.array([1, 1], np.int32)
        normals = np.array([[0, 0, 1], [0, 0, 1]], np.float32)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "frame.png"
            im = np.zeros((240, 320, 3), np.uint8)
            cv2.rectangle(im, (110, 70), (210, 170), (220, 220, 220), -1)  # true wall
            # Dark visitor obliterating right half of wall + extending 25 px past it (strong false edge!)
            cv2.rectangle(im, (165, 40), (235, 220), (30, 30, 30), -1)
            cv2.imwrite(str(path), im)
            pm = np.zeros((240, 320), np.uint8)
            pm[38:222, 163:237] = 255
            c = dict(
                id="visit",
                width=320,
                height=240,
                f_mm=22.5,
                path=str(path),
                frame_file=path.name,
                sharpness=25.0,
                blurred=False,
                pos=[0, 0, 0],
                basis=np.eye(3).tolist(),
            )
            r, _ = frame_score(c, (tri, own, normals), ["wall"], {}, person_mask=pm, min_sharpness=7.5)
            # Unmasked sees the visitor occluding the right wall edge -> high error / fail
            self.assertEqual(r["verdict"], "fail")
            self.assertGreater(r["objects"]["wall"]["p90_cm"], 10.0)
            # Masked excludes visitor from BOTH image edges and wall edges -> clean pass on surviving left/top/bottom edges
            self.assertEqual(r["masked"]["verdict"], "pass")
            self.assertLessEqual(r["masked"]["objects"]["wall"]["p90_cm"], 10.0)
            self.assertGreater(r["masked"]["edges_excluded_by_person_mask"], 20)

            # Blur filter drops low-sharpness frame from masked while keeping it in unmasked
            c_blur = dict(c, sharpness=3.2, blurred=True)
            rb, _ = frame_score(c_blur, (tri, own, normals), ["wall"], {}, person_mask=pm, min_sharpness=7.5)
            self.assertEqual(rb["verdict"], "fail")
            self.assertEqual(rb["masked"]["dropped_reason"], "blur")
            self.assertEqual(rb["masked"]["verdict"], "dropped_blur")


if __name__ == "__main__":
    unittest.main()
