"""Post-aggregation temperature and class-bias calibration."""
import numpy as np


def calibrate_probabilities(probabilities, calibration=None):
    p = np.asarray(probabilities, dtype=np.float64)
    if not calibration:
        return p
    temperature = float(calibration['temperature'])
    bias = np.asarray(calibration['bias'], dtype=np.float64)
    if temperature <= 0 or not np.isfinite(temperature) or bias.shape != (4,) or not np.isfinite(bias).all():
        raise ValueError('Invalid CNN calibration parameters')
    scores = np.log(np.clip(p, 1e-8, 1)) / temperature + bias
    scores -= scores.max(axis=-1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=-1, keepdims=True)
