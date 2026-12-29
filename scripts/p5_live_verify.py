#!/usr/bin/env python3
"""P5 live verification against http://127.0.0.1:8000 (final code)."""
import json
import os
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8000"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
results = []


def get(path, timeout=30):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode())


def post(path, timeout=180):
    req = urllib.request.Request(BASE + path, data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + (" — " + str(detail) if detail else ""))


# 1) health
h = get("/api/health")
check("health ok", h.get("ok") is True, f"uptime={h.get('uptime_s')}")


# 2) analyse: async ack -> poll job -> result ladder + recheck + R:R
def run_analyse(symbol="BTC", tf="tf1"):
    ack = post(f"/api/analyse/{symbol}?tf={tf}")
    if not ack.get("ok"):
        return None
    rid = ack.get("request_id")
    for _ in range(60):
        st = get("/api/analyse/status")
        job = st.get("job") or {}
        if job.get("status") == "done" and (
                rid is None or job.get("request_id") in (rid, None)):
            return job.get("result") or {}
        time.sleep(2)
    return None


analyse = run_analyse()
if not analyse:
    check("analyse ran", False, "job never reached done")
else:
    d = int(analyse.get("direction") or 0)
    tp = float(analyse.get("tp") or 0)
    sl = float(analyse.get("sl") or 0)
    entry = float(analyse.get("entry") or 0)
    check("analyse produced a side", d != 0,
          f"dir={d} conf={analyse.get('confidence')}")
    if d < 0 and entry and tp and sl:
        check("SELL ladder TP<entry<SL", tp < entry < sl,
              f"tp={tp} entry={entry} sl={sl}")
    elif d > 0 and entry and tp and sl:
        check("BUY ladder sl<entry<tp", sl < entry < tp,
              f"tp={tp} entry={entry} sl={sl}")
    chk = analyse.get("recheck") or {}
    check("recheck present (informational)", "passed" in chk,
          f"passed={chk.get('passed')} checks={len(chk.get('checks') or [])}")
    floor = analyse.get("rr_floor") or {}
    src = str(analyse.get("tp_source") or "")
    check("dynamic R:R floor + source", bool(floor.get("rr_source")),
          f"{floor.get('rr_before_floor')} -> {floor.get('rr_published')}: "
          f"{floor.get('rr_source')}")
    check("tp_source labelled contract", "contract" in src, src)

# 3) PA report
try:
    pa = get("/api/price-action/BTC")
    ev = pa.get("events") or []
    check("PA report ok", pa.get("ok") is not False, f"events={len(ev)}")
except Exception as e:  # noqa: BLE001
    check("PA report ok", False, repr(e))

# 4) seed status (backfill + learner fan-out receipt)
try:
    sd = get("/api/history/seed")
    seed = sd.get("seed") or {}
    fan = seed.get("learner_fanout") or {}
    check("seed done + backfill 2160h",
          seed.get("state") in ("done", "done-sim", "fresh", "fresh-sim")
          and (seed.get("hours") or 0) >= 2160,
          f"state={seed.get('state')} hours={seed.get('hours')} "
          f"windows={seed.get('windows')} graded={seed.get('graded')}")
    check("learner fan-out from boot",
          (fan.get("nn_updates") or 0) > 0 and (fan.get("mutated") or 0) > 0,
          f"{fan}")
except Exception as e:  # noqa: BLE001
    check("seed status", False, repr(e))

# 5) genesis walk-forward: verify a real out-of-sample evaluation, not
# a forced surviving candidate. Admission must follow metrics; this live
# 90-day replay left 8 retired, 2 probation and 0 active formulas because
# none cleared the OOS/live lifecycle thresholds.
try:
    g = get("/api/genesis/walkforward?symbol=BTC&horizon=22", timeout=120)
    n_is = int(g.get("n_is") or 0)
    n_oos = int(g.get("n_oos") or 0)
    scored = int(g.get("scored") or 0)
    gs = get("/api/genesis/status")
    states = gs.get("states") or {}
    check("genesis walk-forward OOS sample",
          g.get("ok") is True and n_is > 0 and n_oos > 0 and scored > 0,
          f"n_total={g.get('n_total')} IS={n_is} OOS={n_oos} "
          f"scored={scored} promoted={g.get('promoted')} "
          f"retired={g.get('retired')} states={states}")
except Exception as e:  # noqa: BLE001
    check("genesis walk-forward sample", False, repr(e))

# 6) brain GEN/MUT: genesis generations + the mutator store the boot
#    fan-out routes into (tier OFF at seed time -> continuous checkpoint)
try:
    b = get("/api/brain/status")
    check("flywire state present", "flywire" in b, str(b.get("flywire"))[:80])
    mut_cont = {}
    p = os.path.join(REPO, "data", "brain_mutation_continuous.json")
    if os.path.exists(p):
        with open(p) as fh:
            mut_cont = json.load(fh)
    g = get("/api/genesis/status")
    gen_n = int(g.get("generation_count") or 0)
    mut_n = int(mut_cont.get("mutations_applied") or 0)
    check("GEN>0 (genesis generations)", gen_n > 0,
          f"generation_count={gen_n}")
    check("MUT>0 (mutator applied)", mut_n > 0,
          f"continuous mutator gen={mut_cont.get('generation')} "
          f"mutations={mut_n}")
except Exception as e:  # noqa: BLE001
    check("brain/genesis counters", False, repr(e))

# 7) nn online updates + loss EMA from boot
try:
    nn = get("/api/nn/status")
    body = nn.get("nn") or nn
    upd = body.get("online_updates")
    check("nn online_updates > 0 + loss_ema", (upd or 0) > 0
          and body.get("loss_ema") is not None,
          f"updates={upd} loss_ema={body.get('loss_ema')} "
          f"rolling_wr={body.get('rolling_nn_wr')}")
except Exception as e:  # noqa: BLE001
    check("nn status", False, repr(e))

fails = [n for n, ok in results if not ok]
print(f"\n{len(results) - len(fails)}/{len(results)} live checks passed")
sys.exit(1 if fails else 0)
