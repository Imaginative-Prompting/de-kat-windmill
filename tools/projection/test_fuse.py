import unittest

import numpy as np

from fuse import even_illumination, read_pixel, weighted_median


class FusionTest(unittest.TestCase):
    def test_weighted_median_ignores_missing_and_low_weight_outlier(self):
        samples=np.array([[[.1]*3,[.6]*3],[[.9]*3,[.2]*3],[[0.]*3,[.4]*3]],np.float32)
        weights=np.array([[3.,1.],[1.,1.],[0.,1.]])
        np.testing.assert_allclose(weighted_median(samples,weights),[[.1]*3,[.4]*3])
        np.testing.assert_allclose(weighted_median(samples[:2,:1],np.ones((2,1))),[[.5]*3])

    def test_bilinear_read_is_linear_light(self):
        rgb=np.array([[[0]*3,[255]*3],[[255]*3,[0]*3]],np.uint8)
        np.testing.assert_allclose(read_pixel(rgb,np.array([[.5,.5],[0.,0.]])),[[.5]*3,[0.]*3])

    def test_chart_holes_cannot_change_constant_albedo(self):
        rgb=np.zeros((64,64,3),np.float32);groups=np.zeros((64,64),np.uint8)
        rgb[8:56,15:50]=[.25,.21,.19]; groups[8:56,15:50]=1
        rgb[57:]=.01;groups[57:]=8
        np.testing.assert_allclose(even_illumination(rgb,groups),rgb,atol=1e-6)
