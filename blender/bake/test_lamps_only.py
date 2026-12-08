"""--lamps-only (bake_area.py): which lights the night bake takes, and where it may write.

  python3 -m unittest blender/bake/test_lamps_only.py      (from the repo root; no Blender needed)"""
import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from areas_io import bake_folder, bake_lights, flat_fills, load_areas, night_fit, outdoors, uv_layout_sha256  # noqa: E402


class LampsOnly(unittest.TestCase):
    def setUp(self):
        self.areas = load_areas(HERE / "areas.json")["areas"]

    def test_night_takes_every_lamp_and_no_window(self):
        for name, cfg in self.areas.items():
            day_windows, day_lamps = bake_lights(cfg)
            windows, lamps = bake_lights(cfg, lamps_only=True)
            self.assertEqual(windows, [], name)
            self.assertEqual(lamps, day_lamps, name)
        day_windows, lamps = bake_lights(self.areas["whole-mill"])
        self.assertTrue(day_windows and lamps)

    def test_night_never_writes_over_a_day_bake(self):
        with tempfile.TemporaryDirectory() as tmp:
            day, night = Path(tmp) / "whole-mill", Path(tmp) / "whole-mill-lamps"
            with self.assertRaises(SystemExit):
                bake_folder(day, "whole-mill", True)
            self.assertEqual(bake_folder(night, "whole-mill", True), "whole-mill-lamps")
            night.mkdir()
            (night / "manifest.json").write_text(json.dumps({"area": "whole-mill"}))
            with self.assertRaises(SystemExit):
                bake_folder(night, "whole-mill", True)
            (night / "manifest.json").write_text(json.dumps({"area": "whole-mill", "lamps_only": True}))
            self.assertEqual(bake_folder(night, "whole-mill", True), "whole-mill-lamps")
            with self.assertRaises(SystemExit):
                bake_folder(night, "whole-mill", False)
            self.assertEqual(bake_folder(day, "whole-mill", False), "whole-mill")

    def test_night_paints_no_daylight_by_hand(self):
        self.assertEqual(flat_fills(), (1.0, 0.06))  # the day bake as it was
        self.assertTrue(all(v < 0.01 for v in flat_fills(lamps_only=True)))

    def test_the_yard_stays_dark(self):
        self.assertTrue(all(map(outdoors, ("obj:ext-yard-millstones-1", "part:quay", "part:crane"))))
        self.assertFalse(any(map(outdoors, ("part:shed", "part:floor-1", "obj:display-gf-south-3bay-art"))))

    def test_one_atlas_one_hash(self):
        a = {"b": [(0.25, 0.5), (0.75, 0.5)], "a": [(0.1, 0.2)]}
        self.assertEqual(uv_layout_sha256(a), uv_layout_sha256(dict(sorted(a.items()))))
        self.assertEqual(uv_layout_sha256(a), uv_layout_sha256({**a, "a": [(0.1 + 1e-7, 0.2)]}))
        self.assertNotEqual(uv_layout_sha256(a), uv_layout_sha256({**a, "a": [(0.2, 0.2)]}))
        self.assertNotEqual(uv_layout_sha256(a), uv_layout_sha256({**a, "b": a["b"][::-1]}))

    def test_a_night_bake_must_fit_its_day_bake(self):
        day = {"source_glb_sha256": "glb", "uv_atlas": {"layout_sha256": "atlas"}}
        self.assertIsNone(night_fit(dict(day), day))
        self.assertIn("export", night_fit({**day, "source_glb_sha256": "other"}, day))
        self.assertIn("differently", night_fit({**day, "uv_atlas": {"layout_sha256": "other"}}, day))
        self.assertIn("atlas hash", night_fit(day, {**day, "uv_atlas": {}}))

    def test_the_bake_uses_them(self):
        tree = ast.parse((HERE / "bake_area.py").read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        names = {c.func.id for c in calls}
        self.assertTrue({"bake_lights", "bake_folder", "darken_world", "flat_fills", "outdoors", "rasterize_uv_footprint", "uv_layout_sha256"} <= names)
        lights = next(c for c in calls if c.func.id == "setup_area_lights")
        self.assertIn("lamps_only", [k.arg for k in lights.keywords])


if __name__ == "__main__":
    unittest.main()
