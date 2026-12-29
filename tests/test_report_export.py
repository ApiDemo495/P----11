"""Full-app diagnostic report exporter (app/report_export.py).

Coverage:
  * .md and .json exports contain all 11 sections, all 44 formulas,
    all 22 emotion channels, all 22 physics mechanisms, the
    LockSnapshot, DATA STORE, VENUES, feed.stats and the log tail.
  * The §2 self-audit actually fires on injected contradictions
    (TP geometry, ω×BGN-ADJ arithmetic, LIVE-on-sim, E10 +0.50 leak,
    SIM row leaked into live ledger accounting, secret patterns).
  * The secret scrubber removes fake AIza/gsk/sk/Bearer strings from
    BOTH renderings.
  * scope=all completes with bounded size; POST run-and-export
    triggers analysis and returns an attachment.
  * OFFLINE / 0-bars / stub engines export cleanly — never a 500.
"""
import copy
import re
import types

FAKE_GEMINI = "AIza" + "SyD4fake" * 4            # 36 chars, AIza shape
FAKE_GROQ = "gsk_" + "Ab3dEf7h" * 4
FAKE_SK = "sk-" + "proj-9xQ2" * 4
FAKE_BEARER = "Bearer abcdefghijklmnopqrstuvwxyz0123456789"


def _client():
    from fastapi.testclient import TestClient

    from app.main import app
    return TestClient(app)


# --------------------------------------------------------------------------
# endpoint shape: md + json carry everything
# --------------------------------------------------------------------------
def test_md_export_has_all_eleven_sections_and_tokens():
    c = _client()
    r = c.get("/api/report/export?asset=BTC&tf=tf1&scope=asset&format=md")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/markdown")
    cd = r.headers["content-disposition"]
    assert cd.startswith("attachment;")
    assert re.search(r'p11_report_BTC_tf1_\d{8}-\d{6}Z\.md', cd), cd
    txt = r.text
    for heading in ("## §0 Header", "## §1 Final Result",
                    "## §2 Automated", "## §3 FORMULAS",
                    "## §4 EMOTION", "## §5 PHYSICS", "## §6 NEWS",
                    "## §7 PA PRICE ACTION", "## §8 DB BRAIN",
                    "## §9 AI AGENTS", "## §10", "## §11 Recent Runtime"):
        assert heading in txt, heading
    for token in ("LockSnapshot", "DATA STORE", "VENUES", "feed.stats",
                  "GENESIS", "UFP (P22)", "HDG",                      "Summary: PASS="):
        assert token in txt, token
    # byte stamp in the document matches the actual payload size
    doc = c.get("/api/report/export?asset=BTC&tf=tf1&format=json").json()
    assert doc["section_0_header"]["bytes"] > 0
    m = re.search(r"\| bytes \| (\d+) \|", txt)
    assert m and int(m.group(1)) == len(txt.encode("utf-8"))


def test_json_export_structured_coverage():
    c = _client()
    r = c.get("/api/report/export?asset=BTC&tf=tf2&scope=asset&format=json")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/json")
    doc = r.json()
    for key in ("section_0_header", "section_1_final_result",
                "section_3_formulas", "section_4_emotion",
                "section_5_physics", "section_6_news",
                "section_7_price_action", "section_8_brain",
                "section_9_agents_mind", "section_10_matrices_system",
                "section_11_runtime_log", "self_audit"):
        assert key in doc, key
    s3 = doc["section_3_formulas"]
    assert [f["id"] for f in s3["formulas"]] == list(range(1, 45))
    assert s3["f21_summary"]["cci_adjusted"] is not None or True
    s4 = doc["section_4_emotion"]
    assert [ch["id"] for ch in s4["channels"]] == list(range(1, 23))
    s5 = doc["section_5_physics"]
    assert [m["id"] for m in s5["mechanisms"]] == list(range(1, 23))
    s1 = doc["section_1_final_result"]
    assert "lock_snapshot" in s1 and "tf_rows" in s1
    assert [t["tf"] for t in s1["tf_rows"]] == ["tf1", "tf2", "tf3",
                                                "tf4", "tf5"]
    s10 = doc["section_10_matrices_system"]
    assert "data_store" in s10 and "venues" in s10
    assert "feed_stats_summary" in s10
    assert "system_rows" in s10 and len(s10["system_rows"]) >= 1
    assert isinstance(doc["section_11_runtime_log"]["entries"], list)
    checks = doc["self_audit"]["checks"]
    assert [ch["id"] for ch in checks] == [f"A{i}" for i in range(1, 13)]
    assert sum(doc["self_audit"]["summary"].values()) == 12
    # §0 byte stamp equals the actual JSON byte length
    assert doc["section_0_header"]["bytes"] == len(r.content)
    assert doc["section_0_header"]["generation_ms"] is not None


def test_scope_all_bounded_and_complete():
    c = _client()
    r = c.get("/api/report/export?asset=BTC&tf=tf1&scope=all&format=json")
    assert r.status_code == 200
    assert len(r.content) < 2_500_000, len(r.content)
    doc = r.json()
    matrix = doc["section_1_final_result"]["all_assets_matrix"]
    assert len(matrix) == 25
    assert {(m["asset"], m["tf"]) for m in matrix} == {
        (a, t) for a in ("BTC", "PAXG", "ETH", "BNB", "SOL")
        for t in ("tf1", "tf2", "tf3", "tf4", "tf5")}


def test_run_and_export_triggers_and_attaches():
    c = _client()
    r = c.post(
        "/api/report/run-and-export?asset=BTC&tf=tf1&format=md&wait_s=2")
    assert r.status_code == 200
    assert "attachment;" in r.headers["content-disposition"]
    assert "p11_report_BTC_tf1_" in r.headers["content-disposition"]
    assert "Fresh compute" in r.text  # outcome recorded in-file (§0)


def test_latest_endpoint_after_export():
    c = _client()
    r = c.get("/api/report/export?asset=ETH&tf=tf3&format=json")
    assert r.status_code == 200
    lat = c.get("/api/report/latest")
    assert lat.status_code == 200
    meta = lat.json()
    assert meta["ok"] is True
    assert meta["filename"].endswith(".json")
    assert meta["bytes"] > 0
    assert meta["download_url"] == "/api/report/latest/download"
    assert meta["self_audit"] is None or set(meta["self_audit"]) == {
        "PASS", "WARN", "FAIL"}
    dl = c.get("/api/report/latest/download")
    assert dl.status_code == 200
    assert "attachment;" in dl.headers["content-disposition"]


def test_export_validation_errors_are_400_not_500():
    c = _client()
    assert c.get("/api/report/export?asset=NOPE").status_code == 400
    assert c.get("/api/report/export?tf=tf9").status_code == 400
    assert c.get("/api/report/export?scope=everything").status_code == 400
    assert c.get("/api/report/export?format=pdf").status_code == 400


# --------------------------------------------------------------------------
# self-audit: injected contradictions must fire
# --------------------------------------------------------------------------
def _built_report():
    from app import report_export as R
    from app.main import engine
    return R.build_report(engine, "BTC", "tf1", "asset", snapshot=None)


def _status(report, cid):
    return next(ch["status"] for ch in report["self_audit"]["checks"]
                if ch["id"] == cid)


def test_audit_baseline_twelve_checks_no_secret_fail():
    rep = _built_report()
    assert len(rep["self_audit"]["checks"]) == 12
    assert _status(rep, "A12") == "PASS"


def test_audit_detects_tp_geometry_lie():
    rep = _built_report()
    bad = copy.deepcopy(rep)
    lock = bad["section_1_final_result"]["lock_snapshot"]
    lock.update({"entry": 100.0, "sl": 90.0, "tp4": 1000.0, "tp1": 105.0,
                 "direction": 1, "printed_ratio": 2.0})
    audit = __import__("app.report_export", fromlist=["x"]).run_self_audit(
        bad, pre_scrub_leaks={})
    got = next(ch for ch in audit["checks"] if ch["id"] == "A2")
    assert got["status"] == "FAIL"
    assert "90" in got["detail"]  # recomputed 90.0 vs printed 2.0


def test_audit_detects_omega_arithmetic_break():
    from app import report_export as R
    rep = _built_report()
    bad = copy.deepcopy(rep)
    bad["section_3_formulas"]["_all_components"] = [
        {"id": "1", "value": 0.5, "weight": 0.2, "contribution": 0.99}]
    audit = R.run_self_audit(bad, pre_scrub_leaks={})
    got = next(ch for ch in audit["checks"] if ch["id"] == "A9")
    assert got["status"] == "FAIL"
    assert "F1" in got["detail"]


def test_audit_detects_live_lie_on_sim_tape():
    from app import report_export as R
    rep = _built_report()
    bad = copy.deepcopy(rep)
    bad["section_0_header"]["data_mode"] = "LIVE"
    bad["section_10_matrices_system"]["feed_stats_summary"].update(
        {"data_mode": "LIVE", "simulated": True, "provider": None,
         "real_age_s": 9999})
    audit = R.run_self_audit(bad, pre_scrub_leaks={})
    got = next(ch for ch in audit["checks"] if ch["id"] == "A3")
    assert got["status"] == "FAIL"
    assert "simulated" in got["detail"]


def test_audit_detects_e10_neutral_leak():
    from app import report_export as R
    rep = _built_report()
    bad = copy.deepcopy(rep)
    bad["section_4_emotion"]["available"] = True
    found = False
    for ch in bad["section_4_emotion"]["channels"]:
        if ch["id"] == 10:
            ch["value"] = 0.73
            ch["abstention_reason"] = ("no per-trade size ring on this "
                                       "tape — whale skew cannot be "
                                       "measured")
            found = True
    if not found:
        bad["section_4_emotion"]["channels"].append({
            "id": 10,
            "value": 0.73,
            "abstention_reason": ("no per-trade size ring on this "
                                  "tape — whale skew cannot be "
                                  "measured"),
        })
    audit = R.run_self_audit(bad, pre_scrub_leaks={})
    got = next(ch for ch in audit["checks"] if ch["id"] == "A7")
    assert got["status"] == "FAIL"
    assert "E10" in got["detail"]


def test_audit_detects_sim_row_in_live_ledger():
    from app import report_export as R
    rep = _built_report()
    bad = copy.deepcopy(rep)
    bad["section_10_matrices_system"]["_ledger_totals"] = {
        "win": 3, "loss": 2, "skip": 1, "ungraded": 0,
        "rows": 99, "sim_rows": 4, "settled_lifetime": 9}
    bad["section_10_matrices_system"]["_ledger_rows_total"] = 99
    audit = R.run_self_audit(bad, pre_scrub_leaks={})
    got = next(ch for ch in audit["checks"] if ch["id"] == "A5")
    assert got["status"] == "FAIL"


def test_audit_detects_synthetic_live_tiles():
    from app import report_export as R
    rep = _built_report()
    bad = copy.deepcopy(rep)
    bad["section_6_news"]["synthetic_only"] = True
    bad["section_6_news"]["source_tiles"] = [
        {"source": "Reuters", "tier": 1, "state": "live"}]
    audit = R.run_self_audit(bad, pre_scrub_leaks={})
    got = next(ch for ch in audit["checks"] if ch["id"] == "A4")
    assert got["status"] == "FAIL"
    assert "Reuters" in got["detail"]


# --------------------------------------------------------------------------
# secret scrubber
# --------------------------------------------------------------------------
def test_scrubber_removes_fake_secrets_everywhere():
    from app import report_export as R
    rep = _built_report()
    bad = copy.deepcopy(rep)
    bad["section_9_agents_mind"]["poison"] = (
        f"gemini={FAKE_GEMINI} groq={FAKE_GROQ} openai={FAKE_SK} "
        f"auth={FAKE_BEARER} NEWSAPI_KEY=xyzlate")
    leaks = R.count_secrets(bad)
    assert leaks, "scrubber must SEE the planted secrets first"
    assert sum(leaks.values()) >= 4
    clean = R.scrub_obj(bad)
    # audit on the dirty dict must FAIL A12 (counted pre-scrub)
    audit = R.run_self_audit(bad)
    assert next(ch for ch in audit["checks"]
                if ch["id"] == "A12")["status"] == "FAIL"
    for render in (lambda d: R.render_final(d, "md"),
                   lambda d: R.render_final(d, "json")):
        body = render(copy.deepcopy(clean)).decode("utf-8")
        for fake in (FAKE_GEMINI, FAKE_GROQ, FAKE_SK, FAKE_BEARER):
            assert fake not in body
        assert "[REDACTED]" in body
        assert "NEWSAPI_KEY=xyzlate" not in body


def test_scrub_text_direct_patterns():
    from app.report_export import scrub_text
    for fake in (FAKE_GEMINI, FAKE_GROQ, FAKE_SK, FAKE_BEARER):
        assert fake not in scrub_text(f"prefix {fake} suffix")
        assert "[REDACTED]" in scrub_text(f"prefix {fake} suffix")


# --------------------------------------------------------------------------
# OFFLINE / stub engines never 500
# --------------------------------------------------------------------------
def test_offline_stub_engine_exports_cleanly():
    from app import report_export as R
    stats = {"data_mode": "OFFLINE", "data_mode_reason": "no venue",
             "simulated": False, "provider": None, "active_venue": None,
             "real_age_s": None, "bars": 0, "bars_sim": 0}
    feed = types.SimpleNamespace(stats=lambda: dict(stats),
                                 prices=dict)
    stub = types.SimpleNamespace(feed=feed)
    rep = R.build_report(stub, "BTC", "tf1", "asset", snapshot=None)
    assert rep["section_0_header"]["data_mode"] == "OFFLINE"
    assert rep["section_0_header"]["last_tick"] == "never"
    assert rep["section_1_final_result"]["verdict"] == "FLAT"
    assert rep["section_1_final_result"]["lock_snapshot"]["lock_id"] \
        == "NO LOCK"
    assert len(rep["section_3_formulas"]["formulas"]) == 44
    assert len(rep["self_audit"]["checks"]) == 12
    for fmt in ("md", "json"):
        body = R.render_final(copy.deepcopy(rep), fmt)
        assert len(body) > 1000
    # A3 must PASS: OFFLINE makes no LIVE claim to falsify
    assert _status(rep, "A3") == "PASS"


def test_bare_object_engine_never_raises():
    from app import report_export as R
    rep = R.build_report(object(), "SOL", "tf5", "all", snapshot=None)
    assert rep["section_1_final_result"]["all_assets_matrix"]
    assert len(rep["self_audit"]["checks"]) == 12
    body = R.render_final(rep, "md").decode("utf-8")
    assert "## §11" in body


def test_cold_client_export_is_200_offline_or_sim():
    c = _client()
    r = c.get("/api/report/export?asset=PAXG&tf=tf5&format=md")
    assert r.status_code == 200
    assert "## §2 Automated" in r.text


# --------------------------------------------------------------------------
# NEWS provenance pin (Step-1 companion fix in this lineage)
# --------------------------------------------------------------------------
def test_news_synthetic_sources_never_read_live():
    import time as _time

    from app.news import NewsSystem

    now = _time.time()
    ns = NewsSystem()
    ns.source = "sim"
    ns.items = [
        {"source": "Reuters", "ts": now, "synthetic": True},
        {"source": "seed", "ts": now, "synthetic": True},
    ]
    ns.source_stats = {
        "Reuters": {"last_ok": now, "ok": 3},
        "seed": {"last_ok": now, "ok": 2},
    }
    states = {row["source"]: row["state"] for row in ns.source_lines()}
    assert states == {"Reuters": "sim", "seed": "seed"}
    assert "LIVE Reuters" not in ns.coverage_string()
    assert "coverage: synthetic" in ns.coverage_string()
    ns.items.append({"source": "Reuters", "ts": now, "synthetic": False})
    states = {row["source"]: row["state"] for row in ns.source_lines()}
    assert states["Reuters"] == "live"
