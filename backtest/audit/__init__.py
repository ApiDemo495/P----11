"""Adversarial OOS audit harness: triple-barrier execution + formula ablation.

Strict-empirical contract modules:

* ``tape``       — real OHLCV loading (no synthetic data), 70/30 IS/OOS split
* ``barriers``   — pessimistic triple-barrier engine (no lookahead, friction,
                   R:R floor, margin sizing, horizon caps)
* ``estimators`` — causal vectorised estimators (upgraded/added formulas)
* ``ablation``   — per-formula standalone benchmarking across tf1..tf6
* ``engine``     — continuous (abstention=False) composed engine + 6 gates
"""
