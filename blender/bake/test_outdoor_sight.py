"""outdoor_sight.py without Blender: python3 blender/bake/test_outdoor_sight.py"""
import unittest

import numpy as np

import outdoor_sight as o


def square(x, y, z, w, h):
    """A w x h face in the x-z plane at depth y, facing -y."""
    return np.array([[x, y, z], [x + w, y, z], [x + w, y, z + h], [x, y, z + h]], float)


def wall(y, x0, x1, z0, z1):
    """A hit test: something solid in the plane y, over x0..x1 and z0..z1."""
    def hits(origin, direction, distance):
        origin, direction = np.asarray(origin, float), np.asarray(direction, float)
        if abs(direction[1]) < 1e-9:
            return False
        t = (y - origin[1]) / direction[1]
        p = origin + direction * t
        return 0 < t < distance and x0 <= p[0] <= x1 and z0 <= p[2] <= z1
    return hits


class Sight(unittest.TestCase):
    NORMAL = np.array([0.0, -1.0, 0.0])
    EYES = np.array([[0.0, -20.0, 1.0], [3.0, -60.0, 2.0]])

    def test_a_thin_timber_in_the_open_is_seen(self):
        self.assertTrue(o.sees(square(0, 0, 0, 0.11, 2.0), self.NORMAL, self.EYES, lambda *a: False))

    def test_a_face_behind_a_wall_is_not(self):
        self.assertFalse(o.sees(square(0, 0, 0, 0.2, 0.2), self.NORMAL, self.EYES, wall(-1.0, -50, 50, -50, 50)))

    def test_a_face_turned_away_casts_no_ray_at_all(self):
        def never(*a):
            raise AssertionError("cast a ray behind the face")
        self.assertFalse(o.sees(square(0, 0, 0, 0.2, 0.2), -self.NORMAL, self.EYES, never))

    def test_a_face_hidden_at_its_centre_is_still_seen_toward_a_corner(self):
        # the sign board covers the middle of the jib
        self.assertTrue(o.sees(square(-1.0, 0, 0, 2.0, 0.2), self.NORMAL, self.EYES, wall(-0.003, -0.3, 0.3, -1, 1)))

    def test_only_eyes_with_nothing_above_them_count(self):
        roof = lambda origin, direction, distance: origin[0] < 0  # everything west of x = 0 is indoors
        self.assertEqual(o.under_sky([(-1, 0, 2), (5, 0, 2)], roof), [(5, 0, 2)])


class Charts(unittest.TestCase):
    def test_faces_that_share_an_edge_and_a_plane_make_one_chart_at_their_true_size(self):
        faces = [square(0, 0, 0, 0.1, 2.0), square(0.1, 0, 0, 0.1, 2.0), square(5, 0, 0, 0.5, 0.5)]
        groups = o.charts(faces, [np.array([0.0, -1.0, 0.0])] * 3)
        self.assertEqual(sorted(len(g["faces"]) for g in groups), [1, 2])
        pair = next(g for g in groups if len(g["faces"]) == 2)
        np.testing.assert_allclose(pair["size"], (2.0, 0.2), atol=1e-9)  # laid wide
        for g in groups:
            for i, uv in zip(g["faces"], g["uv"]):
                sides = np.linalg.norm(np.roll(faces[i], -1, axis=0) - faces[i], axis=1)
                np.testing.assert_allclose(np.linalg.norm(np.roll(uv, -1, axis=0) - uv, axis=1), sides, atol=1e-9)
                a = uv[1] - uv[0]
                b = uv[2] - uv[0]
                self.assertGreater(a[0] * b[1] - a[1] * b[0], 0, "a chart is never mirrored")

    def test_a_corner_of_a_box_is_two_charts(self):
        front = square(0, 0, 0, 1, 1)
        side = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]], float)
        groups = o.charts([front, side], [np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0])])
        self.assertEqual(len(groups), 2)


class Packing(unittest.TestCase):
    RES = 512

    def test_new_charts_keep_clear_of_what_is_packed_and_of_each_other(self):
        # an island across the lower half, and one down the right side
        packed = np.array([[[0.05, 0.05], [0.95, 0.5]], [[0.8, 0.5], [0.98, 0.95]]], float)
        free = o.free_cells(packed, self.RES, 0.0065)
        faces = [square(i, 0, 0, 0.12, 1.5) for i in range(12)] + [square(i, 5, 0, 0.5, 0.5) for i in range(6)]
        groups = o.charts(faces, [np.array([0.0, -1.0, 0.0])] * len(faces))
        density, at, missed = o.fit(groups, free)
        self.assertEqual(missed, 0)
        boxes = []
        for g, origin in zip(groups, at):
            uv = np.concatenate(o.chart_uv(g, origin, density, self.RES)) * self.RES
            lo, hi = uv.min(axis=0), uv.max(axis=0)
            self.assertTrue((lo >= 0).all() and (hi <= self.RES).all())
            self.assertGreaterEqual((hi - lo).min(), 3 - 1e-6, "never under three texels across")
            for p in packed * self.RES:
                gap = np.maximum(p[0] - hi, lo - p[1]).max()
                self.assertGreaterEqual(gap, o.KEEP)
            for blo, bhi in boxes:
                self.assertGreaterEqual(np.maximum(blo - hi, lo - bhi).max(), o.APART - 1e-6)
            boxes.append((lo, hi))

    def test_the_density_comes_down_until_all_fit(self):
        free = o.free_cells(np.array([[[0.0, 0.2], [1.0, 1.0]]], float), self.RES, 0.0065)  # a strip along the bottom
        faces = [square(2 * i, 0, 0, 1.0, 1.0) for i in range(30)]
        groups = o.charts(faces, [np.array([0.0, -1.0, 0.0])] * 30)
        density, at, missed = o.fit(groups, free, start=64.0)
        self.assertEqual(missed, 0)
        self.assertLess(density, 64.0)

    def test_the_flat_fill_corner_stays_empty(self):
        free = o.free_cells(np.zeros((0, 2, 2)), self.RES, 0.0065)
        ys, xs = np.nonzero(free)
        self.assertGreaterEqual((np.maximum(xs, ys) * o.CELL - 0.0065 * self.RES).min(), o.KEEP, "texels from the swatch to a free cell")


class LayingOver(unittest.TestCase):
    def setUp(self):
        self.done = np.full((64, 64, 3), 0.25, np.float32)     # the atlas finished without the new chart
        self.raw = np.zeros((64, 64, 3), np.float32)
        self.old = np.zeros((64, 64), bool)
        self.old[10:20, 10:20] = True
        self.new = np.zeros((64, 64), bool)
        self.new[40:44, 40:52] = True
        self.raw[self.new] = 0.9
        self.out = o.lay_over(self.done, self.raw, self.new, self.old)

    def test_the_new_chart_carries_its_own_light_into_its_gutter(self):
        np.testing.assert_allclose(self.out[40:44, 40:52], 0.9)
        np.testing.assert_allclose(self.out[40 - o.GUTTER:44 + o.GUTTER, 40 - o.GUTTER:52 + o.GUTTER], 0.9, atol=1e-6)

    def test_nothing_else_changes(self):
        touched = np.zeros((64, 64), bool)
        touched[40 - o.GUTTER:44 + o.GUTTER, 40 - o.GUTTER:52 + o.GUTTER] = True
        np.testing.assert_array_equal(self.out[~touched], self.done[~touched])

    def test_a_gutter_never_reaches_an_old_islands_margin(self):
        old = self.old.copy()
        old[40:44, 52 + o.KEEP - 1:60] = True                   # closer than the packer would ever put one
        out = o.lay_over(self.done, self.raw, self.new, old)
        near = o._grown(old, o.KEEP - 1) & ~self.new
        np.testing.assert_array_equal(out[near], self.done[near])


if __name__ == "__main__":
    unittest.main()
