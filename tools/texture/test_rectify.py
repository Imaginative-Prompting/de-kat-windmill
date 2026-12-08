import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from rectify import metric_rectangle, raster_size, rectify_pixels, rectify_world
from sample_patch import sample_patch


class Rectification(unittest.TestCase):
    def test_two_recipes_sample_same_pixels_and_retain_provenance(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            y, x = np.indices((40, 40))
            bgr = np.stack((x, y, x+y), axis=-1).astype(np.uint8)
            self.assertTrue(cv2.imwrite(str(root / "frame.png"), bgr))
            base = {"image": "frame.png", "clip": "test.mov", "frame": 3,
                    "seconds": .1, "metres_per_pixel": .05}
            camera = {"clip": "test.mov", "width": 40, "height": 40,
                      "K": [[20, 0, 20], [0, 20, 20], [0, 0, 1]], "distCoeffs": [0]*5,
                      "frames": [{"frame": 3, "seconds": .1, "rvec": [0, 0, 0], "tvec": [0, 0, 1]}]}
            (root / "camera.json").write_text(json.dumps(camera))
            world = base | {"camera": "camera.json", "world_quad_m":
                            [[-.5,-.5,0], [.5,-.5,0], [.5,.5,0], [-.5,.5,0]]}
            pixels = base | {"quad_px": [[10,10], [30,10], [30,30], [10,30]], "size_m": [1,1]}
            recipe = root / "recipe.json"
            for name, spec in (("world", world), ("pixels", pixels)):
                recipe.write_text(json.dumps(spec))
                sample_patch(recipe, root / name)
                record = json.loads((root / name / "provenance.json").read_text())
                self.assertEqual(record["clip"], base["clip"])
                self.assertEqual(record["seconds"], .1)
                self.assertEqual(record["frame"], 3)
                self.assertEqual(record["quad_px"], pixels["quad_px"])
                self.assertEqual(record["actual_metres_per_pixel"], [.05, .05])
                image = cv2.imread(str(root / name / "rectified.png"))
                np.testing.assert_array_equal(image, rectify_pixels(bgr, pixels["quad_px"], (20,20)))
                with self.assertRaises(FileExistsError):
                    sample_patch(recipe, root / name)
            recipe.write_text(json.dumps(world | {"clip": "other.mov"}))
            with self.assertRaisesRegex(ValueError, "different clip"):
                sample_patch(recipe, root / "wrong")

    def test_oblique_world_and_pixel_paths_agree(self):
        y, x = np.indices((180, 240))
        image = np.stack((x, y, (x+y)//2), axis=-1).astype(np.uint8)
        q = np.array([[-.6,-.3,0], [.6,-.3,0], [.6,.3,0], [-.6,.3,0]])
        rectangle, metres = metric_rectangle(q)
        np.testing.assert_allclose(rectangle, q)
        size = raster_size(metres, .02)
        self.assertEqual(size, (60, 30))
        k = np.array([[165.,0,120], [0,165.,90], [0,0,1.]])
        pose = {"rvec": [.2,.48,-.1], "tvec": [0.,0.,2.]}
        tile, corners = rectify_world(image, rectangle, size, {"width":240,"height":180}, pose, k, np.zeros(5))
        np.testing.assert_allclose(tile, rectify_pixels(image, corners, size), atol=1)
        dist = np.array([.5,.05,.005,-.004,0])
        curved, _ = rectify_world(image, rectangle, size, {"width":240,"height":180}, pose, k, dist)
        self.assertGreater(np.max(np.abs(curved.astype(float)-tile)), 1)

    def test_skew_face_keeps_true_scale_with_an_inscribed_rectangle(self):
        q = np.array([[0.,0,0],[2,0,0],[1.6,1,0],[.4,1,0]])
        r, metres = metric_rectangle(q)
        self.assertTrue(np.all(metres > 0))
        self.assertAlmostEqual(np.linalg.norm(r[1]-r[0]), metres[0])
        self.assertAlmostEqual(np.dot(r[1]-r[0], r[3]-r[0]), 0.)
        for p in r[:, :2]:
            self.assertGreaterEqual(cv2.pointPolygonTest(q[:, :2].astype(np.float32), tuple(p), True), -1e-6)

    def test_invalid_or_invisible_patches_fail(self):
        image = np.zeros((50, 50, 3), np.uint8)
        for q in [[[1,1],[30,30],[1,30],[30,1]], [[-20,1],[30,1],[30,30],[-20,30]]]:
            with self.assertRaises(ValueError):
                rectify_pixels(image, q, (20, 20))
        with self.assertRaises(ValueError):
            metric_rectangle([[0,0,0],[1,0,0],[1,1,1],[0,1,0]])
