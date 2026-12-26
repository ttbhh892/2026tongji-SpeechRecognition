import unittest
import numpy as np
from cnn_calibration import calibrate_probabilities
from emotion_trend import emotion_risk


class CalibrationTests(unittest.TestCase):
    def test_identity_and_normalization(self):
        p = np.array([[.44, .16, .12, .28], [.1, .7, .1, .1]])
        result = calibrate_probabilities(p, dict(temperature=1., bias=[0.] * 4))
        np.testing.assert_allclose(result, p, atol=1e-7)
        adjusted = calibrate_probabilities(p, dict(temperature=2., bias=[0., 0., 0., -1.]))
        np.testing.assert_allclose(adjusted.sum(1), 1.)
        self.assertTrue(np.isfinite(adjusted).all())

    def test_ambiguous_fear_does_not_inflate_trend(self):
        self.assertEqual(emotion_risk(dict(neutral=.444, angry=.159, sad=.114, fearful=.283)), 0.)
        self.assertEqual(emotion_risk(dict(neutral=.8, angry=.05, sad=.05, fearful=.1)), 0.)
        self.assertAlmostEqual(emotion_risk(dict(neutral=.1, angry=.8, sad=.05, fearful=.05)), .8)
        self.assertAlmostEqual(emotion_risk(dict(neutral=.1, angry=.05, sad=.05, fearful=.8)), .64)


if __name__ == '__main__':
    unittest.main()
