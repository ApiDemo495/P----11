"""P18 must not depend on sklearn inspecting another thread's imports."""
import importlib

import numpy as np

from scipy.spatial.distance import pdist

from app.physics import P18_RIPS_QUANTILE, betti_numbers


def test_betti_uses_equivalent_distances_without_sklearn_pairwise(monkeypatch):
    ripser_module = importlib.import_module("ripser.ripser")
    prices = [100 + i * 0.07 + np.sin(i * 0.7) for i in range(40)]
    returns = np.diff(prices) / np.asarray(prices[:-1])
    points = np.column_stack((returns[1:], returns[:-1]))
    # same two thresholds betti_numbers uses: beta0 at the calibrated quantile,
    # beta1 at 2 sigma
    eps0 = float(np.quantile(pdist(points), P18_RIPS_QUANTILE))
    eps1 = 2 * np.std(returns)

    def _cov(dgm, eps):
        return int(np.sum((dgm[:, 0] <= eps) & (np.isinf(dgm[:, 1]) | (dgm[:, 1] > eps))))

    d0 = ripser_module.ripser(points, thresh=eps0, maxdim=0)["dgms"][0]
    d1 = ripser_module.ripser(points, thresh=eps1, maxdim=1)["dgms"][1]
    expected = (_cov(d0, eps0), _cov(d1, eps1))

    def fail(*args, **kwargs):
        raise AssertionError("sklearn pairwise path was used")

    monkeypatch.setattr(ripser_module, "pairwise_distances", fail)
    assert betti_numbers(prices) == expected
