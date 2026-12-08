"""A building's roof from its 3D BAG heights: a gable stays a gable, a flat roof with a shaft on it stays flat.

  27-windmill/local/venv/bin/python tools/city/test_build_city.py      (numpy, as build_city.py needs)"""
import unittest

import build_city


def row(median, seventieth, ridge, kind="slanted"):
    return {"b3_h_maaiveld": 0.3, "b3_h_50p": median, "b3_h_70p": seventieth, "b3_h_nok": ridge, "b3_h_min": 3.0, "b3_dak_type": kind}


class Roofs(unittest.TestCase):
    def test_a_gable_is_pitched(self):
        eave, rise = build_city.heights_of({}, row(6.0, 6.8, 8.0), 90, 1)
        self.assertGreater(rise, 2.0)
        self.assertAlmostEqual(eave + rise, 8.0 - 0.3, places=3)

    def test_a_spike_over_a_flat_roof_does_not_pitch_it(self):
        # OSM way 285290186, behind the bridge in IMG_2058: 8.4 m of roof under a 19.6 m point.
        eave, rise = build_city.heights_of({}, row(8.399, 8.419, 19.631), 582, 285290186)
        self.assertEqual(rise, 0.0)
        self.assertAlmostEqual(eave, 8.419 - 0.3, places=3)


if __name__ == "__main__":
    unittest.main()
