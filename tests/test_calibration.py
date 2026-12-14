"""Statistics used to calibrate the sensor noise."""

import numpy as np
import pytest

from svs.calibration import fit_linear_sigma, robust_stats, sigma_scale, sign_agreement


def test_calibration_statistics():
    rng = np.random.default_rng(0)
    x = rng.normal(0.3, 0.2, 5000)
    x[:50] = 40.0                                   # outliers do not move robust stats
    med, sig, n = robust_stats(x)
    assert med == pytest.approx(0.3, abs=0.02) and sig == pytest.approx(0.2, rel=0.08) and n == 5000
    rows = [(d, 0.0, 0.1 + 0.01 * d, 50) for d in (5, 15, 25, 35)]
    a, b = fit_linear_sigma(rows)
    assert a == pytest.approx(0.1) and b == pytest.approx(0.01)
    assert sign_agreement(np.array([1.0, -2.0, 3.0]), np.array([2.0, -1.0, -3.0])) == pytest.approx(2 / 3)

    distance = rng.uniform(10, 40, 3000)
    sigma = 0.05 * distance
    error = rng.normal(0, 1, 3000) * sigma * 2.0     # sensor twice as noisy as reported
    scale, _ = sigma_scale(distance, error, sigma, np.arange(0, 60, 5.0))
    assert scale == pytest.approx(2.0, rel=0.1)
