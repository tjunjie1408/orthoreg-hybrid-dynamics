import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "claims/pendulum_table1/src"))

from audit_orthoreg import (  # noqa: E402
    derivative_mse,
    orthogonality_penalty,
    pendulum_support_mask,
    support_metrics,
)


def test_empirical_orthogonality_penalty():
    features = np.array([[[1, 0], [1, 2]]])
    residual = np.array([[[2, -1], [0, 3]]])
    # Cross-moments are [[1, 1], [0, 3]] after division by two samples.
    assert orthogonality_penalty(features, residual) == pytest.approx(11.0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pendulum_support_metrics(dtype):
    truth = pendulum_support_mask(["x1", "x0", "sin(1 x0)"])
    np.testing.assert_array_equal(truth, [[True, True], [False, False], [False, True]])
    coefficients = np.array([[1, -0.001], [0.01, -0.0009], [0, -1]], dtype=dtype)
    active, count, f1 = support_metrics(coefficients, truth)
    np.testing.assert_array_equal(active, [[True, False], [True, False], [False, True]])
    assert count == 3
    assert f1 == pytest.approx(2 / 3)


@pytest.mark.parametrize("split, scale", [("id", 100), ("ood_t3", 0.01)])
def test_normalized_derivative_mse_display(split, scale):
    target = np.array([[1, 0], [0, 3]])
    # Mean elementwise squared error is 1 and the mean vector norm is 2.
    result = derivative_mse(target + 1, target, split)
    assert result["mse"] == pytest.approx(1.0)
    assert result["normalized"] == pytest.approx(1 / (4 + 1e-8))
    assert result["table_display"] == pytest.approx(scale / (4 + 1e-8))
