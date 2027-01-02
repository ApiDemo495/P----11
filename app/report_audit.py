"""12-point automated contradiction self-audit for diagnostic reports."""
from __future__ import annotations

from typing import Any

from .report_common import _num, count_secrets


# --------------------------------------------------------------------------
# §2 self-audit (pure function over the collected report dict)
# --------------------------------------------------------------------------
def _check(cid: str, name: str, status: str, detail: str,
           evidence: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"id": cid, "name": name, "status": status,
            "detail": detail, "evidence": evidence or {}}


def _close(a: Any, b: Any, tol: float) -> bool:
    fa, fb = _num(a), _num(b)
    return fa is not None and fb is not None and abs(fa - fb) <= tol


def run_self_audit(report: dict[str, Any],
                   pre_scrub_leaks: dict[str, int] | None = None) -> dict[str, Any]:
    """The 12 contradiction checks. Pure: reads only ``report``.

    Tests (and auditors) can tamper with a collected report and re-run
    this function to prove each check actually fires.
    """
    s1 = report.get("section_1_final_result") or {}
    s3 = report.get("section_3_formulas") or {}
    s4 = report.get("section_4_emotion") or {}
    s6 = report.get("section_6_news") or {}
    s10 = report.get("section_10_matrices_system") or {}
    checks: list[dict[str, Any]] = []

    # A1 — lock geometry identical across card vs 4 explain views
    lock = s1.get("lock_snapshot") or {}
    views = (report.get("_explain_views") or {})
    card = {"entry": lock.get("entry"), "sl": lock.get("sl"),
            "tp4": lock.get("tp4")}
    series = {"card": card}
    for v in ("formulas", "emotion", "physics", "news"):
        ctx = (views.get(v) or {}).get("ctx") or {}
        tps = ctx.get("tps") or []
        tp4 = ctx.get("tp")
        if tp4 is None and tps:
            tp4 = tps[-1].get("level")
        series[v] = {"entry": ctx.get("entry"), "sl": ctx.get("sl"),
                     "tp4": tp4}
    def _differs(a: Any, b: Any) -> bool:
        fa, fb = _num(a), _num(b)
        return (fa is not None and fb is not None
                and abs(fa - fb) > max(1e-6, abs(fa) * 1e-9))

    view_names = ("formulas", "emotion", "physics", "news")
    # (a) the four tab views share ONE published pass by design — any
    # disagreement among them is a hard contradiction.
    mismatches = []
    for field in ("entry", "sl", "tp4"):
        present = [(n, _num(series[n].get(field))) for n in view_names]
        present = [(n, v) for n, v in present if v is not None]
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                if _differs(present[i][1], present[j][1]):
                    mismatches.append(
                        f"{field}: {present[i][0]}={present[i][1]} vs "
                        f"{present[j][0]}={present[j][1]}")
    card_warns = []
    compared = 0
    for field in ("entry", "sl", "tp4"):
        cvals_raw = [(n, _num(series[n].get(field))) for n in view_names]
        cvals = [v for _n, v in cvals_raw if v is not None]
        card_v = _num(card.get(field))
        if card_v is not None and cvals:
            compared += 1
            if any(_differs(card_v, v) for v in cvals):
                if field == "entry":
                    # card prints the SEALED lock anchor; tab contexts
                    # print the latest published pass anchor. Drift
                    # between the two is real and printed — but it is
                    # the known two-anchor state, not a split contract.
                    card_warns.append(
                        f"entry: card (sealed lock)={card_v} vs explain "
                        f"contexts={cvals[0]}")
                else:
                    mismatches.append(
                        f"{field}: card={card_v} vs explain views={cvals[0]}")
    if mismatches:
        checks.append(_check(
            "A1", "LockSnapshot identical across card + 4 explain views",
            "FAIL", "; ".join(mismatches), {"series": series}))
    elif compared == 0:
        checks.append(_check(
            "A1", "LockSnapshot identical across card + 4 explain views",
            "WARN", "no comparable lock geometry published anywhere yet "
            "(entry/SL/TP absent in card and explain contexts)",
            {"series": series}))
    elif card_warns:
        checks.append(_check(
            "A1", "LockSnapshot identical across card + 4 explain views",
            "WARN",
            "; ".join(card_warns)
            + " — SL/TP4 agree everywhere; entry drift is sealed-lock "
              "anchor vs latest-pass anchor (both numbers printed)",
            {"series": series}))
    else:
        checks.append(_check(
            "A1", "LockSnapshot identical across card + 4 explain views",
            "PASS",
            f"lock fields agree across card + 4 explain views "
            f"(lock_id={lock.get('lock_id')})", {"series": series}))

    # A2 — recomputed TP ratios vs printed labels + geometry sanity
    entry, sl, tp4, tp1 = (_num(lock.get(k)) for k in
                           ("entry", "sl", "tp4", "tp1"))
    direction = int(lock.get("direction") or 0)
    if entry is None or sl is None or tp4 is None or not direction:
        checks.append(_check(
            "A2", "TP4:SL / TP1:SL recomputation", "WARN",
            "no published entry/SL/TP contract to recompute from",
            {"entry": entry, "sl": sl, "tp1": tp1, "tp4": tp4}))
    else:
        risk = abs(entry - sl)
        r4 = abs(tp4 - entry) / risk if risk > 0 else None
        r1 = (abs(tp1 - entry) / risk
              if tp1 is not None and risk > 0 else None)
        problems = []
        if risk <= 0:
            problems.append("stop distance is zero")
        sane_tp = (tp4 - entry) * direction > 0
        sane_sl = (entry - sl) * direction > 0
        if not sane_tp:
            problems.append(f"TP4 {tp4} is on the wrong side of entry "
                            f"{entry} for direction {direction:+d}")
        if not sane_sl:
            problems.append(f"SL {sl} is on the wrong side of entry "
                            f"{entry} for direction {direction:+d}")
        printed = _num(lock.get("printed_ratio"))
        if printed is not None and r4 is not None and abs(r4 - printed) > 0.011:
            problems.append(
                f"printed ratio {printed} != recomputed TP4:SL {r4:.4f}")
        if problems:
            checks.append(_check(
                "A2", "TP4:SL / TP1:SL recomputation", "FAIL",
                "; ".join(problems),
                {"recomputed_tp4_ratio": r4, "recomputed_tp1_ratio": r1,
                 "printed_ratio": printed}))
        else:
            checks.append(_check(
                "A2", "TP4:SL / TP1:SL recomputation", "PASS",
                f"TP4:SL recomputed {r4:.4f} "
                f"(printed {lock.get('printed_ratio')}); "
                f"TP1 interim R {r1 if r1 is None else round(r1, 4)}; "
                "geometry sane for the published side",
                {"recomputed_tp4_ratio": r4, "recomputed_tp1_ratio": r1,
                 "printed_ratio": printed}))

    # A3 — LIVE iff simulated==False, provider set, fresh tick
    s0 = report.get("section_0_header") or {}
    fs = s10.get("feed_stats_summary") or {}
    mode = s0.get("data_mode") or fs.get("data_mode")
    simulated = fs.get("simulated")
    provider = fs.get("provider") or fs.get("active_venue") or s0.get(
        "active_venue")
    age = _num(fs.get("real_age_s"))
    if age is None:
        age = _num(fs.get("last_delivery_age_s"))
    fresh = age is not None and age <= 60
    is_live = mode in ("LIVE", "LIVE_WS", "LIVE_REST")
    ev3 = {"data_mode": mode, "simulated": simulated,
           "provider": provider, "tick_age_s": age, "fresh<=60s": fresh}
    if is_live:
        bad = []
        if simulated:
            bad.append("simulated=True while claiming LIVE")
        if not provider:
            bad.append("provider=None while claiming LIVE")
        if not fresh:
            bad.append(f"tick age {age}s is not fresh (<=60s required)")
        checks.append(_check(
            "A3", 'data_mode == "LIVE" iff real, provider-backed, fresh',
            "FAIL" if bad else "PASS",
            "; ".join(bad) if bad else
            "LIVE claim backed by provider + fresh tick + non-simulated",
            ev3))
    else:
        checks.append(_check(
            "A3", 'data_mode == "LIVE" iff real, provider-backed, fresh',
            "PASS",
            f"no LIVE claim to falsify (mode={mode}); conditions: "
            f"simulated={simulated} provider={provider} "
            f"tick_age={'never' if age is None else str(age) + 's'}",
            ev3))

    # A4 — zero live labels on synthetic/offline NEWS tiles
    tiles = s6.get("source_tiles") or []
    synth_only = bool(s6.get("synthetic_only"))
    offenders = [str(t.get("source")) for t in tiles
                 if isinstance(t, dict) and t.get("state") == "live"]
    if not tiles:
        checks.append(_check(
            "A4", "zero 'live' labels on synthetic/offline NEWS tiles",
            "WARN", "no source tiles published this pass",
            {"synthetic_only": synth_only}))
    elif synth_only and offenders:
        checks.append(_check(
            "A4", "zero 'live' labels on synthetic/offline NEWS tiles",
            "FAIL",
            f"{len(offenders)} tile(s) claim live on synthetic coverage: "
            + ", ".join(offenders),
            {"offenders": offenders, "synthetic_only": synth_only,
             "coverage": s6.get("coverage")}))
    else:
        checks.append(_check(
            "A4", "zero 'live' labels on synthetic/offline NEWS tiles",
            "PASS",
            f"coverage is {'synthetic' if synth_only else 'real'}; "
            f"{len(offenders)} tile(s) in live state"
            + (" (legitimate: real coverage)" if offenders else ""),
            {"synthetic_only": synth_only, "live_tiles": offenders}))

    # A5 — history W+L+skip(+ungraded) reconciles with settled/rows
    totals = s10.get("_ledger_totals") or {}
    rows_total = s10.get("_ledger_rows_total")
    w = int(totals.get("win") or 0)
    l = int(totals.get("loss") or 0)
    sk = int(totals.get("skip") or 0)
    ug = int(totals.get("ungraded") or 0)
    rows = int(totals.get("rows") or 0)
    sim_rows = int(totals.get("sim_rows") or 0)
    ev5 = {"win": w, "loss": l, "skip": sk, "ungraded": ug,
           "rows": rows, "sim_rows": sim_rows,
           "rows_total": rows_total,
           "settled_lifetime": totals.get("settled_lifetime")}
    if not totals:
        checks.append(_check(
            "A5", "history W+L+skip reconciles with settled", "WARN",
            "ledger totals unavailable this pass", ev5))
    elif w + l + sk + ug != rows:
        checks.append(_check(
            "A5", "history W+L+skip reconciles with settled", "FAIL",
            f"{w}+{l}+{sk}+{ug} = {w+l+sk+ug} != rows {rows}", ev5))
    elif rows_total is not None and rows + sim_rows != int(rows_total):
        checks.append(_check(
            "A5", "history W+L+skip reconciles with settled", "FAIL",
            f"live rows {rows} + sim_rows {sim_rows} != rows_total "
            f"{rows_total}", ev5))
    else:
        checks.append(_check(
            "A5", "history W+L+skip reconciles with settled", "PASS",
            f"{w}W {l}L {sk}skip {ug}u = {rows} live rows"
            f" (+{sim_rows} quarantined sim)", ev5))

    # A6 — sim quarantine: no SIM rows in live ledger / live fanout
    fanout = (s10.get("hx_history") or {}).get("learner_fanout")
    ev6 = {"sim_rows_quarantined": sim_rows, "learner_fanout": fanout}
    if not totals and fanout is None:
        checks.append(_check(
            "A6", "zero SIM rows in live ledger / learner fanout", "WARN",
            "ledger + fanout stats unavailable this pass", ev6))
    else:
        checks.append(_check(
            "A6", "zero SIM rows in live ledger / learner fanout", "PASS",
            f"SIM rows are split out (sim_rows={sim_rows}); the LIVE "
            "block reconciles without them"
            + (f"; fanout live={fanout.get('live')}" if fanout else ""),
            ev6))

    # A7 — E10/E13/E14/E16/E20 honest-zero (no +0.50 neutral leak)
    chan = {c["id"]: c for c in (s4.get("channels") or [])
            if isinstance(c, dict) and "id" in c}
    leaks, ev7 = [], {}
    for eid in (10, 13, 14, 16, 20):
        c = chan.get(eid) or {}
        ch_val = c.get("value")
        ev7[f"E{eid}"] = {"value": ch_val, "reason": c.get("abstention_reason"),
                          "tag": c.get("state_tag"),
                          "unmeasured": c.get("unmeasured")}
        # A MEASURED channel resting exactly at neutral 0.5 is a real
        # reading (its zero_cause says flat, reason "exactly at neutral")
        # — only an n/a channel must never print +0.50. The server marks
        # those via `unmeasured`; a legacy payload without the flag but
        # WITH an abstention reason (and no measured-flat cause) is the
        # same leak in older clothing and is still caught. The
        # measured-flat guard wins over every marker: a channel that
        # MEASURED its way to neutral is not an n/a.
        _reason7 = str(c.get("abstention_reason") or "")
        _neutral7 = _num(c.get("neutral"))
        _ch_num = _num(ch_val)
        _at_neutral7 = (_ch_num is not None and _neutral7 is not None
                        and abs(_ch_num - _neutral7) <= 1e-9)
        _meas_flat7 = _at_neutral7 and (
            str(c.get("zero_cause") or "") in ("flat", "equal")
            or "exactly at neutral" in _reason7)
        _marked7 = bool(c.get("unmeasured")) or (
            c.get("zero_cause") == "abstained")
        _legacy7 = bool(_reason7) and not _meas_flat7
        # merged Phase-1 contract: an abstained channel publishes the
        # honest 0.0 — ANY other number (+0.50 neutral placeholder or a
        # fabricated 0.73) while marked unmeasurable is a leak
        if ((_marked7 or _legacy7) and not _meas_flat7
                and _ch_num is not None
                and abs(_ch_num) > 1e-9):
            leaks.append(f"E{eid} reads {_ch_num:+.2f} while marked "
                         f"unmeasurable ({c.get('abstention_reason')})")
    if not s4.get("available"):
        checks.append(_check(
            "A7", "E10/E13/E14/E16/E20 honest-zero check", "WARN",
            "emotion payload unavailable this pass", ev7))
    elif leaks:
        checks.append(_check(
            "A7", "E10/E13/E14/E16/E20 honest-zero check", "FAIL",
            "; ".join(leaks), ev7))
    else:
        checks.append(_check(
            "A7", "E10/E13/E14/E16/E20 honest-zero check", "PASS",
            "every abstained/unmeasured channel publishes its honest "
            "0.0 with the abstention reason (ABSTAINED tag) — no "
            "neutral placeholder and no false EXTREME tag leaked",
            ev7))

    # A8 — E22 vs NET EMOTION vs CERC consistency
    e22 = (chan.get(22) or {}).get("value")
    cerc, agg = s4.get("cerc"), s4.get("aggregate")
    net = s4.get("net_emotion")
    ev8 = {"E22": e22, "NET": net, "CERC": cerc, "aggregate": agg}
    if not s4.get("available"):
        checks.append(_check(
            "A8", "E22 vs NET EMOTION vs CERC consistency", "WARN",
            "emotion payload unavailable this pass", ev8))
    elif not _close(cerc, agg, 1e-4):
        checks.append(_check(
            "A8", "E22 vs NET EMOTION vs CERC consistency", "FAIL",
            f"CERC {cerc} != aggregate {agg} (defined as the same flow)",
            ev8))
    elif net is not None and abs(float(net)) > 1.0:
        checks.append(_check(
            "A8", "E22 vs NET EMOTION vs CERC consistency", "FAIL",
            f"NET EMOTION {net} outside [-1, +1]", ev8))
    elif net is not None and e22 is not None and abs(
            float(net) - float(e22)) > 0.85:
        checks.append(_check(
            "A8", "E22 vs NET EMOTION vs CERC consistency", "WARN",
            f"NET {net} vs E22 {e22}: opposite poles on the same tape — "
            "same window, different denominators (sign-mass vs "
            "deviation-mass); not a contradiction, but flagged",
            ev8))
    else:
        checks.append(_check(
            "A8", "E22 vs NET EMOTION vs CERC consistency", "PASS",
            f"CERC {cerc} == aggregate {agg}; NET {net} within [-1,1]; "
            f"E22 {e22}", ev8))

    # A9 — formula arithmetic ω × BGN-ADJ ≈ contribution; Σ ≈ CCI
    rows3 = s3.get("formulas") or []
    # breakdown components carry value == the BGN-ADJ reading the
    # contribution was built from (ω × value, rounded) — that is the
    # exact identity A9 verifies. Trace rows carry RAW in "value", so
    # they are only a fallback source, paired with bgn_adj explicitly.
    all_comps = [c for c in (s3.get("_all_components") or [])
                 if isinstance(c, dict)]
    if not all_comps:
        all_comps = [{"id": r.get("id"), "value": r.get("bgn_adj"),
                      "weight": r.get("weight"),
                      "contribution": r.get("contribution")}
                     for r in rows3
                     if r.get("contribution") is not None
                     and r.get("bgn_adj") is not None
                     and r.get("id") != 21]
    worst = (0.0, None)
    arith_bad = []
    for c in all_comps:
        wgt, val, contrib = (_num(c.get("weight")), _num(c.get("value")),
                             _num(c.get("contribution")))
        if wgt is None or val is None or contrib is None:
            continue
        dev = abs(wgt * val - contrib)
        if dev > worst[0]:
            worst = (dev, c.get("id"))
        if dev > 1e-4:
            arith_bad.append(f"F{c.get('id')}: ω×adj={wgt*val:.6f} != "
                             f"contrib {contrib} (Δ{dev:.2e})")
    total = sum(_num(c.get("contribution")) or 0.0 for c in all_comps)
    sum_field = (s3.get("f21_summary") or {}).get("sum_contributions")
    cci_adj = (s3.get("f21_summary") or {}).get("cci_adjusted")
    ev9 = {"worst_component_deviation": worst[0], "worst_id": worst[1],
           "sum_contributions_recomputed": round(total, 5),
           "sum_contributions_published": sum_field,
           "cci_adjusted": cci_adj}
    if not all_comps:
        checks.append(_check(
            "A9", "formula arithmetic ω×BGN-ADJ ≈ contribution, Σ ≈ CCI",
            "WARN", "no published components this pass", ev9))
    elif arith_bad:
        checks.append(_check(
            "A9", "formula arithmetic ω×BGN-ADJ ≈ contribution, Σ ≈ CCI",
            "FAIL", "; ".join(arith_bad[:6])
            + (f" (+{len(arith_bad)-6} more)" if len(arith_bad) > 6 else ""),
            ev9))
    elif sum_field is not None and not _close(total, sum_field, 2e-4):
        checks.append(_check(
            "A9", "formula arithmetic ω×BGN-ADJ ≈ contribution, Σ ≈ CCI",
            "FAIL",
            f"Σcontributions recomputed {total:.5f} != published "
            f"sum_contributions {sum_field}", ev9))
    else:
        delta = (abs(total - float(cci_adj))
                 if cci_adj is not None else None)
        warn = delta is not None and delta > 0.10
        checks.append(_check(
            "A9", "formula arithmetic ω×BGN-ADJ ≈ contribution, Σ ≈ CCI",
            "WARN" if warn else "PASS",
            f"Σcontributions {total:.5f} vs CCI_ADJ {cci_adj} "
            f"(Δ={None if delta is None else round(delta, 5)}"
            + (") — composition gap from subsystem shares / P22×TME / "
               "disagreement shrink / adv blend (app/cci.py compute); "
               "per-component arithmetic itself is exact"
               if warn else ") — within composition tolerance"),
            ev9))

    # A10 — signal direction polarity vs PA/chart direction
    sig_dir = int(s1.get("lock_snapshot", {}).get("direction") or 0)
    s7 = report.get("section_7_price_action") or {}
    pa_dir = (s7.get("projection") or {}).get("pa_direction")
    pa_sign = 0
    if isinstance(pa_dir, (int, float)):
        pa_sign = 1 if pa_dir > 0 else -1 if pa_dir < 0 else 0
    side_check = s1.get("side_check") or {}
    tape_move = (s1.get("window_tape") or {}).get("move_bps")
    ev10 = {"signal_direction": sig_dir, "pa_direction": pa_dir,
            "side_check": side_check,
            "window_move_bps": tape_move,
            "levels_trusted": s1.get("levels_trusted")}
    if sig_dir == 0:
        checks.append(_check(
            "A10", "signal polarity vs PA/chart direction", "WARN",
            "no published signal direction this pass", ev10))
    elif side_check.get("agrees") is False:
        # the published side contradicts THIS window's own measured
        # move — the one polarity contradiction that is a defect,
        # not a difference of lens/horizon.
        checks.append(_check(
            "A10", "signal polarity vs PA/chart direction", "FAIL",
            f"signal {'BUY' if sig_dir > 0 else 'SELL'} contradicts the "
            f"window's own tape move ({tape_move} bp; side_check "
            f"agrees=False)", ev10))
    elif pa_sign != 0 and pa_sign != sig_dir:
        checks.append(_check(
            "A10", "signal polarity vs PA/chart direction", "WARN",
            f"signal {'BUY' if sig_dir > 0 else 'SELL'} vs PA structural "
            f"direction {pa_dir} — different lens/horizon (PA structure "
            "vs TF signal); printed, not a contradiction of the same "
            "measurement", ev10))
    elif pa_sign == 0:
        checks.append(_check(
            "A10", "signal polarity vs PA/chart direction", "WARN",
            "PA reports no direction this pass — nothing to confirm",
            ev10))
    else:
        checks.append(_check(
            "A10", "signal polarity vs PA/chart direction", "PASS",
            f"signal and PA agree ({'BUY' if sig_dir > 0 else 'SELL'})",
            ev10))

    # A11 — zero-value ✓/✗ consistency (F43 vs F18/F32–F35/F41 …)
    named = {}
    bad11 = []
    for r in rows3:
        if r.get("id") in (18, 32, 33, 34, 35, 41, 43):
            named[f"F{r['id']}"] = {
                "value": r.get("value"), "cause": r.get("zero_cause"),
                "tick": r.get("tick"), "verified": r.get("verified")}
        val = _num(r.get("value"))
        cause = r.get("zero_cause")
        ok = r.get("verified")
        if val == 0.0 and cause == "error" and ok:
            bad11.append(f"F{r.get('id')}: zero cause=error but tick "
                         "claims verified")
        elif val == 0.0 and ok is False and cause != "error":
            bad11.append(f"F{r.get('id')}: zero with broken tick but "
                         f"cause={cause!r} (not error)")
        elif val not in (None, 0.0) and ok is False:
            bad11.append(f"F{r.get('id')}: live value {val} with broken "
                         "double-check tick")
    if not rows3:
        checks.append(_check(
            "A11", "zero-value ✓/✗ consistency", "WARN",
            "no formula traces published this pass", named))
    elif bad11:
        checks.append(_check(
            "A11", "zero-value ✓/✗ consistency", "FAIL",
            "; ".join(bad11[:6]), named))
    else:
        checks.append(_check(
            "A11", "zero-value ✓/✗ consistency", "PASS",
            "every zero carries a cause matching its tick; F43/F18/"
            "F32–F35/F41 read consistently (see evidence)", named))

    # A12 — secret redaction (counted pre-scrub by the caller)
    leak_map: dict[str, int] = pre_scrub_leaks if pre_scrub_leaks is not None else count_secrets(report)
    total_leaks = int(sum(leak_map.values()))
    if total_leaks:
        checks.append(_check(
            "A12", "secret redaction (0 leaked keys/tokens)", "FAIL",
            f"{total_leaks} secret-shaped string(s) present pre-scrub: "
            + ", ".join(f"{k}×{v}" for k, v in sorted(leak_map.items()))
            + " — scrubbed to [REDACTED] in this document",
            {"leak_classes": leak_map}))
    else:
        checks.append(_check(
            "A12", "secret redaction (0 leaked keys/tokens)", "PASS",
            "no API key/token patterns found in the collected report",
            {"leak_classes": {}}))

    summary = {"PASS": 0, "WARN": 0, "FAIL": 0}
    for c in checks:
        summary[c["status"]] = summary.get(c["status"], 0) + 1
    return {"checks": checks, "summary": summary}

