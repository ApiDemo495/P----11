"""Per-timeframe measurement lab.

Everything the per-tf policy in ``app/tf_policy.py`` claims is produced by
this package from real Binance tape (the GitHub-hourly mirror; see
``backtest/cache/*_1h.csv`` and ``backtest/REAL_RESULTS.md`` for
provenance). Nothing here uses synthetic bars; a cell that cannot be
measured on the tape is reported as unmeasured instead of estimated.

Modules
-------
core      tape access, first-touch settlement, causal geometry, friction
horizon   the execution-horizon multipliers (1x..8x) per lane
rules     direction rules (momentum, fade, tape, physics blocks) and
          their per-cell, walk-forward-selected precedence
"""
