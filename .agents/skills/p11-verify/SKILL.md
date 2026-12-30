---
name: p11-verify
description: End-to-end release verification checklist for ApiDemo495/P----11 (ruff E9/F821, JS syntax & setInterval==1, pytest, live :8000 API smoke, 390x844 mobile browser check, explicit PID cleanup, and GitHub Actions boot+ci check). Use before committing/pushing changes or reporting completion.
---

# P----11 Verification Runbook

Run all applicable checks in order from the repo root (`/home/antigravity/ApiDemo495/P----11`) and report exact outputs.

## 1. Static Checks
```bash
ruff check --select E9,F821 app/ scripts/ tests/
node --check static/app.js
if [ -f static/orderflow_ui.js ]; then node --check static/orderflow_ui.js; fi
rg -c "setInterval\(" static/app.js   # must equal 1
git diff --check
```
- Confirm `ruff.toml` contains NO `F821` per-file ignores.
- If `static/*.js` changed, verify `app.js?v=...` (or matching cache-buster) was bumped in `static/index.html`.

## 2. Automated Tests
```bash
.venv/bin/python -m pytest -q <touched-and-core-test-files>
```
- Confirm zero unexpected failures or skips, and never weaken assertions to force green.
- Test cold-DB paths (missing `lake.db`) when changing `trigger_engine.py`, `cost_gate.py`, or `orderflow_engine.py`.

## 3. Live `:8000` API Smoke
- Start server cleanly (`uvicorn app.main:app --host 127.0.0.1 --port 8000` as daemon/explicit PID).
- Wait for `GET /api/health` returning `ok: true` and verify `commit` matches current `HEAD`.
- Smoke:
  - `GET /api/triggers?equity=10` (check `PAXG` routes to `spot` / `spot_generic`, `long_only: true`, `uses_funding: false`, `EXPERIMENTAL (PAPER-ONLY)`, `PAXG_tsmom_30_60_LO`).
  - `GET /api/orderflow/PAXG` (`lake.db:spot_taker_buy_base`).
  - `GET /api/tsmom/portfolio?equity=10` (check `backtest_caveats`, `capital_table`).
  - `GET /api/sync/state/BTC?tf=tf1`.
- Confirm zero tracebacks and zero `403`/`500` errors in uvicorn logs.

## 4. Mobile `390x844` Browser Check
- Delegate to a browser check at `390x844` verifying:
  - Zero horizontal overflow (`scrollWidth <= innerWidth`).
  - Zero console errors from the app itself.
  - `PAXG` shows live spot price, `PAXG_tsmom_30_60_LO`, and `brain disabled (opt-in)` when `P11_ENABLE_FLYWIRE` is unset.
  - Switching assets never displays stale cross-asset data.

## 5. Clean Shutdown & CI
- Stop server by explicit PID / process group / task ID only — **never `pkill -f`**.
- Verify `ps -ef | grep '[u]vicorn app.main:app'` returns nothing.
- After pushing to `origin/arena/cd3d9df2-p-11` (no PR, no force-push), watch both `boot` and `ci` workflows until both finish `completed success`.
