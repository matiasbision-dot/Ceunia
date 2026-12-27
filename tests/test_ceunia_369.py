import unittest

import numpy as np
import pandas as pd

from ceunia_369 import FEATURE_DIM, FeatureEngine, OnlineLinear, SCALES, TradingEngine


def sample_frame(size=120):
    rng = np.random.default_rng(369)
    returns = rng.normal(0.0, 0.001, size)
    close = 100.0 * np.exp(np.cumsum(returns))
    return pd.DataFrame({
        "close": close,
        "volume": rng.integers(100, 1000, size=size),
    })


class FeatureDimensionTests(unittest.TestCase):
    def test_every_scale_returns_nine_finite_features(self):
        frame = sample_frame()
        engine = FeatureEngine(__import__("ceunia_369").Config())
        for scale in SCALES:
            vector = engine.compute(frame, scale, max(SCALES))
            self.assertEqual(vector.shape, (FEATURE_DIM,))
            self.assertTrue(np.isfinite(vector).all())

    def test_model_rejects_wrong_dimension(self):
        model = OnlineLinear(FEATURE_DIM)
        with self.assertRaisesRegex(ValueError, "feature_dimension_mismatch"):
            model.predict(np.zeros(FEATURE_DIM - 1))


class TemporalCausalityTests(unittest.TestCase):
    def test_prediction_at_t_does_not_depend_on_close_t_plus_1(self):
        frame_a = sample_frame()
        frame_b = frame_a.copy()
        index = 60
        frame_b.loc[index + 1, "close"] *= 1.15

        engine_a = TradingEngine(frame_a)
        engine_b = TradingEngine(frame_b)
        prediction_a = engine_a.predict_at(index)[0]
        prediction_b = engine_b.predict_at(index)[0]
        self.assertAlmostEqual(prediction_a, prediction_b, places=12)

    def test_step_targets_next_period_return(self):
        frame = sample_frame()
        engine = TradingEngine(frame)
        result = engine.step(60)
        expected = np.log(frame.close.iloc[61] / frame.close.iloc[60])
        self.assertAlmostEqual(result["actual_next_return"], expected, places=12)

    def test_run_emits_only_signal_rows(self):
        frame = sample_frame()
        result = TradingEngine(frame).run()
        self.assertEqual(len(result), len(frame) - max(SCALES) - 1)
        self.assertIn("position_signal", result.columns)
        self.assertTrue(np.isfinite(result["prediction"]).all())


if __name__ == "__main__":
    unittest.main()
