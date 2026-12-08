"""The reed bank's sloped apron is one strip: neighbouring slopes share their toe (no sawtooth).

  python3 blender/surroundings/test_shore.py      (no Blender needed; as a file, since the package imports it)"""
import ast
import json
import math
import random
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def generator():
    """generate_shore_beschoeiing alone: surroundings.py needs Blender to import."""
    tree = ast.parse((HERE / "surroundings.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "generate_shore_beschoeiing")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    space = {"math": math, "random": random}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, fn], type_ignores=[])), "surroundings.py", "exec"), space)
    return space["generate_shore_beschoeiing"]


class ReedBank(unittest.TestCase):
    def test_neighbouring_slopes_meet(self):
        land = json.loads((HERE.parent / "dimensions.json").read_text())["dims"]["site.land_polygon"]["value"]
        shore = generator()([tuple(p) for p in land], lambda x: 0.0, -0.53)
        sloped = [v for v, _ in shore["timber_skirt_quads"] if abs(v[0][0] - v[3][0]) + abs(v[0][1] - v[3][1]) > 1e-6]
        self.assertGreater(len(sloped), 5)
        tops = {}
        for toe0, toe1, top1, top0 in sloped:
            tops.setdefault(top0[:2], []).append(toe0[:2])
            tops.setdefault(top1[:2], []).append(toe1[:2])
        shared = [toes for toes in tops.values() if len(toes) == 2]
        self.assertGreater(len(shared), 3)
        for a, b in shared:
            self.assertLess(math.dist(a, b), 1e-6)
        for top, toes in tops.items():
            for toe in toes:
                self.assertLessEqual(math.dist(top, toe), 0.48 * 2.0 + 1e-6)


if __name__ == "__main__":
    unittest.main()
