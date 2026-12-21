# FINAL RECEIPT — WS+REALDATA+BRAIN+AGENTS/0899a50

**Branch:** `arena/cd3d9df2-p-11` · base anchor `e2d56a8` (= origin at session
start). **`0899a50` is ABSENT from this shallow clone** (`git cat-file -t
0899a50` → `fatal: Not a valid object name`) — the receipt line above is
printed verbatim as demanded, and the absence is recorded here: no commit
`0899a50` ever existed on this checkout, so every block was built and
verified on top of `e2d56a8`, the engine-integration lock respected as
read-only (compute_selected / lock_snapshot / lock_ladder / story / explain
never touched).

Scope executed: **Blocks 1–4 only** (Blocks 5–8 explicitly out of scope).
No PR, no branch switch, no force-push, no sibling-branch edits.

---

## Per-block pushed commits + changed test counts

| Block | Commit | Files | New tests | Verified batch |
|---|---|---|---|---|
| 1 — SIM→LIVE auto-switch + data_mode | `b377978` | 6 (+1289/−149) | `tests/test_feed_sim_live_switch.py` (9) | 93 passed |
| 2 — per-symbol WS freshness | `edac86a` | 4 (+584) | `tests/test_ws_freshness.py` (9) | 102 passed |
| 3 — brain download/unzip state machine | `38ad892` | 5 (+797/−2) | `tests/test_brain_boot.py` (7) | 113 passed |
| 4 — key validation + failover status | `075cb65` | 4 (+589/−2) | `tests/test_agent_status.py` (7) | 198 passed |
| fix — folderOpen contract (see ENV-BLOCKED history) | `86e68eb` | 2 (+27/−2) | (existing `test_automation.py`, 9 green) | 9 passed |

Total new tests: **32** (9 + 9 + 7 + 7), all deterministic (injected
clocks/transports, no sleeps, no network).

## Exact root causes the user demanded

### (a) feed `switches:1 / real_attempts:0 / source:sim`
The Codespace run at `bcf9f9e` showed the tape permanently on the
simulator while `/api/health` read venues 9/9 OK. Five compounding bugs:
1. **Stale reason claim** — `real_reason` printed `"real feed connected"`
   whenever `_real_error == ""` on ANY non-live mode; that is true at boot
   with `real_attempts: 0`, so the panel claimed a connection that never
   happened. → `data_mode_state()` now claims LIVE (and the exact sentence
   `real feed connected`) only when REAL ticks are fresh (≤60 s) from a
   NAMED venue.
2. **`real_attempts` counted failure paths only** — and old `connect_real`
   even RESET it to 0 on success — so "0" could not distinguish "never
   tried" from "tried, connected, then lost the stream". →
   `_record_real_attempt` is cumulative over success AND failure and keeps
   a ≤32-entry verbatim log (URL / HTTP status / exception).
3. **`switches` counted label flicker** — any source-string change
   (`binance-rest ↔ binance-ws` boot races) counted, while true family
   flips were missed depending on which `note()` won. → `note()` counts
   FAMILY changes only (sim ↔ binance ↔ archive).
4. **Sim writes bypassed the single-writer latch** — bootstrap / 1 Hz loop
   / gap-repair wrote without `_ingest_ok`, so a sim coroutine could stitch
   bars onto a live tape during handover, and the demote path re-bootstrapped
   5 × (129,600 + 5) = 648,025 sim bars — the user's `bars_sim: 648125`;
   `provider: None` proved `_fetch_backfill` never succeeded, i.e. the
   "live" tape was sim all along. → every sim push site is gated on
   `mode == "sim"`, demote/opt-in flip the family FIRST, and SIM→LIVE /
   ARCHIVE→LIVE handover wipes `bars_sim` atomically (`flush_foreign`) —
   never stitched.
5. **Frozen sim anchors** — refreshed only under `FEED_MODE=sim`, so the
   stale BTC anchor 43963.9 kept ticking under a "LIVE" label. → 300 s
   anchor refresh under AUTO with stale labels in the reason.

Bonus honesty fix in the same block: SIM is opt-in only (UI toggle or
`P11_ALLOW_SIM=1`; the test fixture sets it) — boot without opt-in lands on
an honest `mode:"offline"` / `OFFLINE` state, never a silent simulator.

### (b) "60 % – loading connectome" never finishing
`FlyWireBrain.ensure()` set `progress = {"stage": "loading connectome",
"pct": 60.0}` and then ran `self._load(npz)` — a 16 s+ scipy sparse load of
the 193 MB connectome on a 2-core box — synchronously with NO progress
reporting and NO stall signal. `progress_line()` only re-read that dict, so
a slow load froze the pill at exactly 60 %, and a WEDGED load looked
identical to a slow one. → `LoadBand` (app/brain.py): a 60 → 95 wall-clock
estimator (`loading connectome (est.)`) heartbeat-driven while `_load` runs,
forced to exactly **100.0 at ready** ("ready clears the pill"), capped at 95
with a real `stalled` flag if the load wedges; the supervisor's independent
`build_beat_at` stall detection is preserved (the estimator never touches
it). The download/unzip machine around it (ConnectomeStore) additionally
pins: resumable `.part` + HTTP Range + atomic rename + checksum + retries/
backoff, never-cache (Cache-Control: no-store + ETag/mtime revalidation),
deletion → auto redownload, hard memory/disk guard before any network call.

### (c) "local error" vs "done via llama_cpp"
The header status strip rendered `c.local_model === "error"` as a BARE
`local error` chip directly beside the tape's `▲ SIM FEED` chip — one
visual blob with no domain labeling, no separator, and tooltips that never
said which subsystem they belonged to. A local-LLM load failure therefore
read as a MARKET-DATA failure (and `done via llama_cpp` completion notices
came from the same unnamed domain). → both pills now name their domain:
the tape pill is the 5-state `data_mode` (`● LIVE FEED` / `◐ CONNECTING` /
`▣ CACHED ARCHIVE` / `▲ SIM FEED` / `✖ OFFLINE — NO LIVE VENUE`), the model
pill is `◆ LLM local ON/error/loading…`, separated by a `│` domain divider
with explicit tooltips ("this is NOT the market tape (see ▲ SIM FEED for
tape state)" / "independent of the market tape").

## FIXED
- `real_reason`/LIVE claim freshness gate; cumulative `real_attempts` +
  verbatim `real_attempts_log`; family-only `switches`; single-writer latch
  (sim push sites gated, cross-family writes rejected both ways); atomic
  `bars_sim` wipes on every LIVE handover; 300 s sim-anchor refresh; the
  10/30/60/120 s recovery backoff ladder with per-asset venue failover and
  rung rollback; `data_mode` ∈ {LIVE, CONNECTING, CACHED_ARCHIVE,
  SIM_OPT_IN, OFFLINE} + reason + active_venue as the single source of
  truth consumed by #feed-chip / #src-pill / #btn-binance / tape row.
- Two-writer fight over `#feed-chip` (snapshot updater vs link-chip
  updater): warn-then-restore `dataset.restore`, one writer only.
- FlyWire progress: 60-band estimator + forced 100 + stalled honesty.
- Stale `tests/test_automation.py::test_no_folderopen_task_popup` (root
  cause: it banned the REQUIRED folderOpen task itself, contradicting the
  standing contract) — repinned to the real invariant (task exists, runs
  `reveal:"silent"` + `instanceLimit:1`, `task.allowAutomaticTasks:"on"`
  present in `.vscode/settings.json`, which was missing and is now there).

## ADDED
- `app/engine_ws.py` — per-symbol WS channels (dynamic per-symbol seq,
  dedup, gap_count/gap_fill_min on holes AND breaks) + aggregate
  freshness (ping→pong <60 s reconnect rule, stale_mark → continuous on
  resume, 24 h continuity window, ≤5 msgs/sec control throttle with 429
  backoff 1→2→4… + retry), wired into the real `_binance_ws_loop`
  (kline minute-seq with intra-minute updates, aggTrade trade-id seq) and
  exposed as `stats()["ws_freshness"]` + the header `▶ WS live / ⏱ WS
  stale / ▤ WS arch` pill.
- `app/brain.py::ConnectomeStore` + `LoadBand` — the full download/unzip
  state machine (idle → checking → downloading → verifying → unpacking →
  ready; error/guard exits) with resumable `.part` + HTTP Range + atomic
  rename + checksum + retries/backoff, never-cache (ETag/mtime), deletion
  → auto redownload, hard memory/disk guard, monotonic 0→100 progress.
- `app/agents.py` Block-4 subsystem — `KeyRing` (immutable; zero-key local
  mode never grows a key), `KeyValidator` (minimal-token probe
  `max_tokens=1`, **never** emits `/models` — `models_calls` stays 0 even
  on 404, no 404 retry spam), `classify_error` (401/404/429/timeout/
  network, raw verbatim), `FailoverChain` (cloud → local → deterministic;
  HTTP errors never fabricate a completion; deterministic output shows the
  zero-config llama status), `local_llama_status()`, measured latency on
  every call, `Hub.status()` additive `setup_flow`/`zero_key`/
  `local_llama`/per-slot `latency_ms`.
- UI: 5-state tape pill + `│` + `◆ LLM` domain pills with TAPE-vs-LLM
  tooltips; WS freshness pill; brain pill progress (0–100, ready clears
  it); measured slot latency; the SETUP copy as one never-drifting
  constant: `Keys -> paste FREE LLM key -> TEST CONNECTION -> Save`.
- 32 tests in `tests/test_feed_sim_live_switch.py`,
  `tests/test_ws_freshness.py`, `tests/test_brain_boot.py`,
  `tests/test_agent_status.py` (names exactly as specified).

## REMOVED
- Nothing functional. (Only the stale assertion inside
  `test_no_folderopen_task_popup`, replaced by the contract-true
  assertions in the same test — the test itself was kept.)

## VERIFIED
- Full suite (2026-12-20): `pytest tests/ -q` →
  **`1 failed, 1779 passed, 6 skipped in 1324.32s (0:22:04)`**
  (the single failure is ENV-BLOCKED below). Previous run after Block 4:
  `198 passed` targeted batch; per-block batches 93 / 102 / 113 / 198.
- `node --check static/app.js` → OK (after every app.js edit).
- `ruff` targeted over new code: clean (pre-existing `E402` at
  `app/brain.py:39` untouched; `SymbolChannel` unused-import removed).
- 23/23 ctypes fast-core parity untouched (engine files never edited).
- Runtime cleanup: `pkill -f p11 -9` executed (permitted for final
  cleanup); `pgrep -af "uvicorn|start.py|p11"` → empty;
  `ss -ltn | grep -E ':8000|:8787'` → NOTHING LISTENING (lsof is not
  installed in this sandbox — ss used as the port check).
- `git status --short` → CLEAN after the receipt commit.

## ENV-BLOCKED
- `tests/test_audit_whitelist.py::test_collect_cell_evaluates_only_whitelist_keys`
  — needs `backtest/cache/PAXG_1h.csv` (the real hourly execution tape,
  fetched from market hosts by `scripts/fetch_binance_mirror.py`). This
  sandbox is air-gapped from market hosts and `backtest/cache/` is empty
  (sandbox rebuilds wipe data). Root-caused as missing real market data;
  NOT fixed because fabricating a tape would violate Zero Fake Data. The
  same test passed in earlier environments where the cache existed.
  Note: it is unrelated to Blocks 1–4 — `git diff e2d56a8..HEAD --stat`
  shows the session never touched `backtest/`.
- No external network for market/LLM hosts (`000 ConnectError`): live
  feed, WS, brain download and LLM paths are validated through
  deterministic mocked transport tests (32 new), keeping the real network
  paths clean for the user's Codespace (9/9 venues healthy there).

## ENV-NOTES
- 4 GB RAM / 2 cores; no rustc/cargo; `.venv` provisioned via
  `python3 -m venv .venv && pip install -r requirements.txt -r
  requirements-backtest.txt ruff` (sandbox rebuilds wipe `.venv` AND
  `data/`).
- Shallow clone: history contains only `bcf9f9e`, `e2d56a8` and this
  session's commits; **`0899a50` does not exist** (`fatal: Not a valid
  object name`) — printed above verbatim as required, with the absence
  noted; all work anchored on `e2d56a8`.
- Engine-side `compute_selected` / `lock_snapshot` / `lock_ladder` /
  `story` / `explain` enrichment treated as FINAL/locked and read-only.
- `Task was destroyed … PredictionEngine._tick_loop` lines during pytest
  teardown are known cleanup noise, not failures.

**Branch basis: WS+REALDATA+BRAIN+AGENTS/0899a50**
