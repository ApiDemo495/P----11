"""Markdown and JSON formatters for diagnostic reports."""
from __future__ import annotations

import json
import time
from typing import Any

from .report_common import _SYMBOLS, _TFS, finite


# --------------------------------------------------------------------------
# renderers
# --------------------------------------------------------------------------
def _cell_md(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:.6g}"
    s = str(v).replace("\n", " ").replace("|", "\\|")
    return s[:220] + ("…" if len(s) > 220 else "")


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "---|" * len(headers)]
    for r in rows:
        out.append("| " + " | ".join(_cell_md(c) for c in r) + " |")
    return out


def _kv(title: str, pairs: list[tuple[str, Any]]) -> list[str]:
    out = [f"**{title}**", ""]
    out += _table(["Field", "Value"],
                  [[k, v] for k, v in pairs if v is not None])
    out.append("")
    return out


def _json_block(obj: Any, cap: int = 6000) -> str:
    try:
        s = json.dumps(finite(obj), ensure_ascii=False, indent=1,
                       default=str)
    except (TypeError, ValueError, OverflowError):
        s = str(obj)
    if len(s) > cap:
        s = s[:cap] + "\n… (truncated for readability; structured JSON "
        "export carries the full value)"
    return "```json\n" + s + "\n```"


def render_markdown(report: dict[str, Any]) -> str:
    L: list[str] = []
    s0 = report.get("section_0_header") or {}
    meta = report.get("meta") or {}
    L.append(f"# P11 Full-App Diagnostic Report — {meta.get('asset')} "
             f"{meta.get('tf')} ({meta.get('scope')})")
    L.append("")
    L.append("> One file for external audit: the final trade contract "
             "and its exact confidence chain, all 44 formulas, "
             "all 22 emotion channels, all 22 physics mechanisms, every "
             "news headline, the full price-action event log, brain / "
             "agents / MIND state, every matrix, SYSTEM + DATA STORE + "
             "VENUES + feed.stats, and the runtime log tail. Secrets "
             "appear as [REDACTED].")
    L.append("")
    L.append("## §0 Header & Runtime Metadata")
    L.append("")
    summ = s0.get("self_audit_summary") or {}
    L += _kv("Runtime", [
        ("exported_at_utc", s0.get("exported_at_utc")),
        ("exported_at_ist", s0.get("exported_at_ist")),
        ("git_commit (§0)", s0.get("git_commit")),
        ("git_branch", s0.get("git_branch")),
        ("data_mode", s0.get("data_mode")),
        ("data_mode_reason", s0.get("data_mode_reason")),
        ("active_venue", s0.get("active_venue")),
        ("transport", s0.get("transport")),
        ("last_tick", s0.get("last_tick")),
        ("scope", s0.get("scope")),
        ("asset", s0.get("asset")), ("tf", s0.get("tf")),
        ("analysis_run_id", s0.get("analysis_run_id")),
        ("lock_id", s0.get("lock_id")),
        ("generation_ms", s0.get("generation_ms")),
        ("bytes", s0.get("bytes")),
        ("self_audit",
         (f"PASS={summ.get('PASS')} WARN={summ.get('WARN')} "
          f"FAIL={summ.get('FAIL')}")),
    ])
    t = s0.get("timings") or {}
    L += _kv("Timings", [(k, t.get(k)) for k in
                         ("uptime_s", "loop_lag_s", "grc_ms", "snapshot_ms",
                          "last_fired_age_s")])
    fc = s0.get("fresh_compute") or {}
    if fc.get("triggered"):
        L += _kv("Fresh compute (POST run-and-export)", [
            ("triggered_at_utc", fc.get("triggered_at_utc")),
            ("succeeded", fc.get("succeeded")),
            ("timed_out", fc.get("timed_out")),
            ("waited_s", fc.get("waited_s")),
            ("trigger_response", fc.get("trigger_response")),
        ])

    # §1 ────────────────────────────────────────────────────────────────
    s1 = report.get("section_1_final_result") or {}
    lock = s1.get("lock_snapshot") or {}
    L.append("## §1 Final Result & Trade Contract (DASH BOARD)")
    L.append("")
    L += _kv("Verdict", [
        ("verdict", s1.get("verdict")), ("side", s1.get("side")),
        ("badge_verdict", s1.get("badge_verdict")),
        ("tier", s1.get("tier")),
        ("abstention_mode", s1.get("abstention_mode")),
        ("no_data", s1.get("no_data")),
        ("no_data_reason", s1.get("no_data_reason")),
        ("confidence", s1.get("confidence")),
        ("available", s1.get("available")),
    ])
    L.append("**LockSnapshot**")
    L.append("")
    L += _table(["Field", "Value"], [
        ["lock_id", lock.get("lock_id")], ["entry", lock.get("entry")],
        ["SL", lock.get("sl")], ["TP1 (10m)", lock.get("tp1")],
        ["TP2 (20m)", lock.get("tp2")], ["TP3 (30m)", lock.get("tp3")],
        ["TP4 (horizon)", lock.get("tp4")],
        ["CONTRACT ratio", lock.get("contract_ratio_text")],
        ["TP1 interim", lock.get("tp1_interim_text")],
        ["printed ratio", lock.get("printed_ratio")],
        ["expiry_utc", lock.get("expiry_utc")],
        ["expiry_ist", lock.get("expiry_ist")],
        ["TP levels source", lock.get("tp_levels_source")],
    ])
    L.append("")
    if lock.get("canonical"):
        L.append("Canonical contract (verbatim):")
        L.append("")
        L.append(_json_block(lock["canonical"], cap=2500))
        L.append("")
    if lock.get("prediction_lock"):
        L.append("Prediction lock (verbatim):")
        L.append("")
        L.append(_json_block(lock["prediction_lock"], cap=2500))
        L.append("")
    chain = s1.get("confidence_chain") or []
    L.append(f"**Confidence chain (base → final, {len(chain)} steps, "
             "verbatim)**")
    L.append("")
    if chain:
        L += _table(["Step", "Label", "Value", "Detail"],
                    [[c.get("step"), c.get("label"), c.get("value"),
                      c.get("detail")] for c in chain
                     if isinstance(c, dict)])
    else:
        L.append("_No confidence chain published this pass._")
        L.append("")
    if s1.get("conf_trace"):
        L.append("**Confidence trace (post-stages)**")
        L.append("")
        L.append(_json_block(s1["conf_trace"], cap=2500))
        L.append("")
    sz = s1.get("sizing") or {}
    L += _kv("Position sizing", [
        ("equity_usdt", sz.get("equity_usdt")),
        ("risk_pct", sz.get("risk_pct")),
        ("stop_distance", sz.get("stop_distance")),
        ("stop_distance_source", sz.get("stop_distance_source")),
        ("risk_amount", sz.get("risk_amount")),
        ("size", sz.get("size")), ("size_source", sz.get("size_source")),
        ("sizing_source", sz.get("sizing_source")),
        ("base_confidence", s1.get("base_confidence")),
        ("final_confidence", s1.get("final_confidence")),
        ("penalty", s1.get("penalty")),
        ("penalty_capped", s1.get("penalty_capped")),
        ("floor", s1.get("floor")),
    ])
    L.append("**Live 5-asset ticker strip**")
    L.append("")
    tick = s1.get("ticker_strip") or {}
    L += _table(["Asset", "Price", "Mode"],
                [[s, (tick.get(s) or {}).get("price"),
                  (tick.get(s) or {}).get("mode")] for s in _SYMBOLS])
    L.append("**All 5 TF rows (tf1=60m tf2=130m tf3=247m tf4=360m/6h "
             "tf5=720m/12h)**")
    L.append("")
    L += _table(["TF", "Minutes", "Side", "Verdict", "Confidence", "Tier",
                 "Entry", "TP", "SL", "Expiry UTC", "Status", "Lock"],
                [[r.get("tf"), r.get("minutes"), r.get("side"),
                  r.get("verdict"), r.get("confidence"), r.get("tier"),
                  r.get("entry"), r.get("tp"), r.get("sl"),
                  r.get("expiry_utc"), r.get("status"),
                  r.get("lock_id")]
                 for r in s1.get("tf_rows") or []])
    if s1.get("all_assets_matrix"):
        L.append("**All 5 assets × 5 TFs (compact, scope=all)**")
        L.append("")
        L += _table(["Asset", "TF", "Side", "Verdict", "Confidence",
                     "Entry", "TP", "SL", "Lock"],
                    [[r.get("asset"), r.get("tf"), r.get("side"),
                      r.get("verdict"), r.get("confidence"),
                      r.get("entry"), r.get("tp"), r.get("sl"),
                      r.get("lock_id")]
                     for r in s1["all_assets_matrix"]])

    # §2 audit ───────────────────────────────────────────────────────────
    audit = report.get("self_audit") or {}
    L.append("## §2 Automated Consistency & Contradiction Self-Audit")
    L.append("")
    sm = audit.get("summary") or {}
    L.append(f"**Summary: PASS={sm.get('PASS')} WARN={sm.get('WARN')} "
             f"FAIL={sm.get('FAIL')}**")
    L.append("")
    L += _table(["#", "Check", "Status", "Detail"],
                [[c.get("id"), c.get("name"), c.get("status"),
                  c.get("detail")] for c in audit.get("checks") or []])
    for c in audit.get("checks") or []:
        ev = c.get("evidence") or {}
        if ev:
            L.append(f"- {c.get('id')} evidence: "
                     f"`{json.dumps(finite(ev), default=str)[:900]}`")
    L.append("")

    # §3 formulas ────────────────────────────────────────────────────────
    s3 = report.get("section_3_formulas") or {}
    L.append("## §3 FORMULAS — F1–F44 + F21 CCI")
    L.append("")
    f21 = s3.get("f21_summary") or {}
    L += _kv("F21 CCI summary", [
        ("cci_raw", f21.get("cci_raw")),
        ("cci_adjusted_raw", f21.get("cci_adjusted_raw")),
        ("cci_adjusted", f21.get("cci_adjusted")),
        ("base_confidence", f21.get("base_confidence")),
        ("final_confidence", f21.get("final_confidence")),
        ("direction", f21.get("direction")),
        ("verdict", f21.get("verdict")),
        ("noise_floor", f21.get("noise_floor")),
        ("sum_contributions", f21.get("sum_contributions")),
        ("stuck_flat_check", (f21.get("stuck_flat_check") or {}).get("note")),
    ])
    if f21.get("top_contributors"):
        L.append("**Top contributors**")
        L.append("")
        L += _table(["ID", "Name", "Contribution"],
                    [[c.get("id"), c.get("name"), c.get("contribution")]
                     for c in f21["top_contributors"]])
    if f21.get("forward_probabilities") is not None:
        L.append("**Forward probabilities (verbatim)**")
        L.append("")
        L.append(_json_block(f21["forward_probabilities"], cap=3000))
        L.append("")
    if f21.get("fusion_inputs") is not None:
        L.append("**Fusion inputs (verbatim)**")
        L.append("")
        L.append(_json_block(f21["fusion_inputs"], cap=3000))
        L.append("")
    if s3.get("why_text"):
        L.append("**WHY (formulas view)**")
        L.append("")
        L.append("> " + str(s3["why_text"]).replace("\n", "\n> "))
        L.append("")
    L.append("**All 44 registered formulas**")
    L.append("")
    L += _table(["ID", "Name", "Domain", "RAW", "BGN-ADJ", "ω WEIGHT",
                 "CONTRIBUTION", "tick", "verified", "bars", "µs",
                 "accuracy", "zero reason"],
                [[r.get("id"), r.get("name"), r.get("domain"),
                  r.get("raw"), r.get("bgn_adj"), r.get("weight"),
                  r.get("contribution"), r.get("tick"), r.get("verified"),
                  r.get("bars_span"), r.get("compute_us"),
                  r.get("accuracy_last"), r.get("zero_reason")]
                 for r in s3.get("formulas") or []])
    L.append("**Formula expressions & per-TF readings "
             "(tf1–tf5 raw/adj)**")
    L.append("")
    for r in s3.get("formulas") or []:
        per = r.get("per_tf") or {}
        per_s = "; ".join(
            f"{t}: raw={_cell_md((per.get(t) or {}).get('raw'))} "
            f"adj={_cell_md((per.get(t) or {}).get('adj'))}"
            for t in _TFS)
        L.append(f"- F{r.get('id')} {r.get('name')}: "
                 f"{r.get('expression') or 'identity not published'} "
                 f"| {per_s} | z: {r.get('z_note')}")
    L.append("")
    if s3.get("subsystem_components"):
        L.append("**Subsystem components (brain/emotion/physics/news/"
                 "advanced rows beyond F1–F44)**")
        L.append("")
        L += _table(["ID", "Name", "Value", "ω", "Contribution"],
                    [[c.get("id"), c.get("name"), c.get("value"),
                      c.get("weight"), c.get("contribution")]
                     for c in s3["subsystem_components"]])
    # §4 emotion ─────────────────────────────────────────────────────────
    s4 = report.get("section_4_emotion") or {}
    L.append("## §4 EMOTION — E1–E22 + Ekman Prototype")
    L.append("")
    dom = s4.get("dominant") or {}
    pe = s4.get("primary_emotion") or {}
    fg = s4.get("fear_greed") or {}
    L += _kv("Emotion summary", [
        ("dominant", f"{dom.get('name')} (E{dom.get('id')}, "
                     f"value {dom.get('value')}, "
                     f"intensity {dom.get('intensity')})"
                     if dom else None),
        ("runner_up", (dom.get("runner_up") or {}).get("name")
                      if isinstance(dom.get("runner_up"), dict) else None),
        ("primary_emotion_display", pe.get("display")),
        ("primary_intensity", pe.get("intensity")),
        ("primary_runner_up", (pe.get("runner_up") or {}).get("display")
                              if isinstance(pe.get("runner_up"), dict)
                              else None),
        ("valence_russell", (s4.get("core_affect") or {}).get("valence")),
        ("arousal", (s4.get("core_affect") or {}).get("arousal")),
        ("PAD", json.dumps(finite(s4.get("pad") or {}), default=str)),
        ("fear_greed_model_index", fg.get("index")),
        ("fear_greed_label", fg.get("label")),
        ("fear_greed_published", fg.get("published_index")),
        ("fear_greed_model_minus_published",
         fg.get("model_minus_published")),
        ("fear_greed_partial", fg.get("partial")),
        ("action_tendency", (s4.get("action_tendency") or {}).get("name")),
        ("CERC", s4.get("cerc")), ("aggregate", s4.get("aggregate")),
        ("NET EMOTION", s4.get("net_emotion")),
        ("agreement", s4.get("agreement")),
        ("breadth", json.dumps(finite(s4.get("breadth") or {}),
                               default=str)),
        ("RTP trauma", s4.get("rtp")), ("TEDR → P6", s4.get("tedr")),
        ("retail", json.dumps(finite(s4.get("retail") or {}), default=str)),
        ("hedge", json.dumps(finite(s4.get("hedge") or {}), default=str)),
    ])
    if s4.get("honest_zeros"):
        L.append("**HONEST ZEROS (unmeasured channels, never imputed)**")
        L.append("")
        for z in s4["honest_zeros"]:
            L.append(f"- E{z.get('id')} [{z.get('cause')}]: "
                     f"{z.get('reason')}")
        L.append("")
    if s4.get("why_text"):
        L.append("**WHY (emotion view)**")
        L.append("")
        L.append("> " + str(s4["why_text"]).replace("\n", "\n> "))
        L.append("")
    if s4.get("available") is False and not s4.get("dominant"):
        L.append("> **EMOTION UNAVAILABLE THIS PASS** — no price tape; all "
                 "22 channels ship their resting defaults ABSTAINED with "
                 "zero deviation. No affect was estimated or imputed.")
        L.append("")
    L.append("**Ekman prototypes**")
    L.append("")
    L += _table(["Prototype", "Display", "Intensity", "Distance",
                 "Valence", "Arousal", "Dominance"],
                [[r.get("prototype"), r.get("display"),
                  r.get("intensity"), r.get("distance"), r.get("valence"),
                  r.get("arousal"), r.get("dominance")]
                 for r in s4.get("ekman_prototypes") or []])
    L.append("**All 22 channels E1–E22** (tag rule: "
             "deviation-from-neutral span-normalized >0.35 EXTREME, "
             ">0.15 ELEVATED; ABSTAINED when the channel itself abstains; "
             "on a no-tape pass an unmeasured channel ships its resting "
             "0.5 (state) or 0.0 (event) default with zero deviation)")
    L.append("")
    L += _table(["ID", "Channel", "Value", "Neutral", "Tag", "w", "Accuracy",
                 "n", "Input source", "Abstention reason"],
                [[r.get("id"), f"{r.get('key')} — {r.get('name')}",
                  r.get("value"), r.get("neutral"), r.get("state_tag"),
                  r.get("weight"), r.get("accuracy"), r.get("n"),
                  r.get("input_source"), r.get("abstention_reason")]
                 for r in s4.get("channels") or []])
    for r in s4.get("channels") or []:
        L.append(f"- E{r.get('id')} calc: {r.get('calculation_note')} "
                 f"| z: {r.get('z_note')}")
    L.append("")

    # §5 physics ─────────────────────────────────────────────────────────
    s5 = report.get("section_5_physics") or {}
    L.append("## §5 PHYSICS — P1–P22 + Estimators + BGN 5×5")
    L.append("")
    L += _kv("Physics summary", [
        ("UFP (P22)", s5.get("ufp_p22")
         if s5.get("ufp_p22") is not None else "— (not published this pass)"),
        ("WFCP", s5.get("wfcp")),
        ("DRPT", (s5.get("drpt_raw_factor") or {}).get("drpt")),
        ("GSPI", (s5.get("gspi_raw_factor") or {}).get("gspi")),
        ("TME (P9) → CCI", (s5.get("tme_to_cci") or {}).get("tme")),
    ])
    est = s5.get("estimators") or {}
    if est:
        L.append("**Estimators**")
        L.append("")
        for k in ("kramers_moyal", "ising", "fdt", "maxent"):
            if est.get(k) is not None:
                L.append(f"- {k}: `{json.dumps(finite(est[k]), default=str)[:700]}`")
        L.append("")
    bgn = s5.get("bgn_5x5")
    if isinstance(bgn, dict) and bgn:
        L.append("**BGN 5×5 coupling matrix (rows=TF, cols=TF)**")
        L.append("")
        L += _table(["TF"] + list(_TFS),
                    [[t] + [((bgn.get(t) or {}).get(t2)) for t2 in _TFS]
                     for t in _TFS])
    if s5.get("why_text"):
        L.append("**WHY (physics view)**")
        L.append("")
        L.append("> " + str(s5["why_text"]).replace("\n", "\n> "))
        L.append("")
    L.append("**All 22 mechanisms P1–P22**")
    L.append("")
    L += _table(["ID", "Name", "Value", "Weight", "Accuracy", "Active",
                 "Intermediates", "Inactive/materiality reason"],
                [[r.get("id"), r.get("name"), r.get("value"),
                  r.get("weight"), r.get("accuracy"), r.get("active"),
                  json.dumps(finite(r.get("intermediates") or {}),
                             default=str),
                  r.get("inactive_reason")]
                 for r in s5.get("mechanisms") or []])

    # §6 news ────────────────────────────────────────────────────────────
    s6 = report.get("section_6_news") or {}
    L.append("## §6 NEWS — Coverage, Indices & Every Headline")
    L.append("")
    cnt = s6.get("counts") or {}
    L += _kv("News coverage", [
        ("coverage", s6.get("coverage")), ("plan", s6.get("plan")),
        ("active_keys_count (never the key)", s6.get("keys_count")),
        ("live/sim/seed items",
         (f"{cnt.get('live_items')} live / {cnt.get('sim_items')} sim / "
          f"{cnt.get('seed_items')} seed (of {cnt.get('total_items')})")),
        ("synthetic_only", s6.get("synthetic_only")),
    ])
    tiles = s6.get("source_tiles") or []
    if tiles:
        L.append("**Source tiles (exact status)**")
        L.append("")
        L += _table(["Source", "Tier", "State"],
                    [[t.get("source"), t.get("tier"), t.get("state")]
                     for t in tiles if isinstance(t, dict)])
    hz = s6.get("per_horizon_indices") or {}
    if hz:
        L.append("**Per-horizon indices**")
        L.append("")
        L += _table(["TF", "Impact", "NIV", "SMD", "Simulated impact"],
                    [[t, (hz.get(t) or {}).get("impact"),
                      (hz.get(t) or {}).get("niv"),
                      (hz.get(t) or {}).get("smd"),
                      (hz.get(t) or {}).get("simulated_impact")]
                     for t in _TFS])
    dc = s6.get("drop_counts") or {}
    L += _kv("Relevance gate & drops", [
        ("filtered_no_relevance", dc.get("filtered_no_relevance")),
        ("last_dropped_count", dc.get("last_dropped_count")),
        ("total_dropped_count", dc.get("total_dropped_count")),
        ("dropped_reasons", json.dumps(finite(dc.get("dropped_reasons")
                                              or {}), default=str)),
        ("filtered_examples", dc.get("filtered_examples")),
        ("dupes", dc.get("dupes")),
    ])
    if s6.get("aggregate") is not None:
        L.append("**Aggregate (decayed, verbatim)**")
        L.append("")
        L.append(_json_block(s6["aggregate"], cap=3000))
        L.append("")
    ems = s6.get("emergency_history") or []
    if ems:
        L.append("**Emergency re-lock history**")
        L.append("")
        L += _table(["UTC", "Asset", "Lock", "Old entry", "New entry",
                     "Reason"],
                    [[e.get("ts_utc"), e.get("asset"), e.get("lock_id"),
                      e.get("old_entry"), e.get("new_entry"),
                      e.get("reason")] for e in ems
                     if isinstance(e, dict)])
    if s6.get("why_text"):
        L.append("**WHY (news view)**")
        L.append("")
        L.append("> " + str(s6["why_text"]).replace("\n", "\n> "))
        L.append("")
    heads = s6.get("headlines") or []
    L.append(f"**Every headline ({len(heads)} retained)**")
    L.append("")
    if heads:
        L += _table(["UTC", "IST", "Headline", "Source", "Tier",
                     "Category", "Sent", "Impact", "Age min", "Scored",
                     "Exclusion reason"],
                    [[h.get("ts_utc"), h.get("ts_ist"), h.get("headline"),
                      h.get("source"), h.get("tier"), h.get("category"),
                      h.get("sentiment"), h.get("impact"),
                      h.get("age_min"), h.get("scored"),
                      h.get("exclusion_reason")] for h in heads])
    else:
        L.append("_No headlines retained._")
        L.append("")

    # §7 price action ────────────────────────────────────────────────────
    s7 = report.get("section_7_price_action") or {}
    L.append("## §7 PA PRICE ACTION — Structure, Top-7 & Full Event Log")
    L.append("")
    if not s7.get("available"):
        L.append(f"_Price-action payload unavailable: "
                 f"{s7.get('error')}_")
        L.append("")
    else:
        L.append(f"Source: {s7.get('source')}")
        L.append("")
        swings = s7.get("swings") or {}
        if isinstance(swings, dict):
            L.append("**Swing matrix (1d/3d/7d/intraday)**")
            L.append("")
            rows_sw = []
            for key in ("1d", "3d", "7d"):
                w = swings.get(key) or {}
                rows_sw.append([key, w.get("structure"), w.get("high"),
                                w.get("low"), w.get("close"),
                                (f"HH={w.get('hh')} HL={w.get('hl')} "
                                 f"LH={w.get('lh')} LL={w.get('ll')}")])
            intra = swings.get("intraday") or s7.get("intraday") or {}
            rows_sw.append(["intraday", intra.get("structure"),
                            intra.get("pivot_highs"),
                            intra.get("pivot_lows"), "", ""])
            L += _table(["Window", "Structure", "High/pivots",
                         "Low", "Close", "HH/HL/LH/LL"], rows_sw)
        fib = s7.get("fib") or {}
        if fib:
            L.append(f"**Premium/Equilibrium/Discount**: zone="
                     f"{fib.get('zone')} retracement="
                     f"{fib.get('retracement')} range "
                     f"{fib.get('low')} → {fib.get('high')} "
                     f"(premium from {fib.get('premium_from')})")
            L.append("")
        counts = s7.get("counts") or {}
        L.append("**Verification Monitor**")
        L.append("")
        L += _table(["Metric", "Value"],
                    [[k, counts.get(k)] for k in
                     ("verified", "step1_only", "rejected", "total",
                      "decided", "verified_rate", "decided_rate")])
        L.append(f"Rule: {s7.get('verification_rule')}")
        L.append("")
        L.append(f"**Top-7 formations** ({s7.get('top7_source')})")
        L.append("")
        for f in s7.get("top7_formations") or []:
            if isinstance(f, dict):
                L.append(f"- {f.get('pattern') or f.get('type')}: "
                         f"{f.get('detail')} [{f.get('status')}] "
                         f"created {f.get('created_utc') or ''} "
                         f"{f.get('created_ist') or ''}")
        L.append("")
        events = s7.get("events") or []
        L.append(f"**Full PA events table ({len(events)} events)**")
        L.append("")
        if events:
            L += _table(["Type", "Detail", "Direction", "Broken/overhead",
                         "Source Δbps", "S1", "S2", "Trigger", "UTC",
                         "IST", "Status/reason"],
                        [[e.get("type") or e.get("pattern"),
                          e.get("detail"),
                          e.get("direction"),
                          e.get("broken") if "broken" in e else
                          e.get("overhead"),
                          e.get("source_agreement_bps"),
                          e.get("step1_ok"), e.get("step2_ok"),
                          e.get("required_trigger_price"),
                          e.get("created_utc"), e.get("created_ist"),
                          e.get("status") or e.get("step2_reason")]
                         for e in events if isinstance(e, dict)])
        proj = s7.get("projection") or {}
        L += _kv("Projection card", [
            ("pa_score", proj.get("pa_score")),
            ("pa_direction", proj.get("pa_direction")),
            ("pa_alignment", proj.get("pa_alignment")),
            ("projected_formation",
             json.dumps(finite(proj.get("projected_formation")
                              or {}), default=str)),
            ("forecast", json.dumps(finite(proj.get("forecast") or {}),
                                    default=str)),
            ("formation_at_utc", proj.get("formation_at_utc")),
            ("formation_at_ist", proj.get("formation_at_ist")),
            ("trigger_price_zone", proj.get("trigger_price_zone")),
            ("p_complete", proj.get("p_complete")),
        ])
        L.append("**Chart overlays summary**")
        L.append("")
        L.append(_json_block(s7.get("chart_overlays") or {}, cap=2500))
        L.append("")
        L.append("**#pa-src agreement**")
        L.append("")
        L.append(_json_block(s7.get("pa_src_agreement") or {}, cap=2500))
        L.append("")

    # §8 brain ───────────────────────────────────────────────────────────
    s8 = report.get("section_8_brain") or {}
    L.append("## §8 DB BRAIN — Hemibrain v1.2 + FlyWire v783 + Live NN")
    L.append("")
    st8 = s8.get("status") or {}
    if st8:
        inst = st8.get("instances") or {}
        if isinstance(inst, dict) and inst:
            L.append("**4-instance consensus**")
            L.append("")
            L.append(_json_block(inst, cap=3000))
            L.append("")
        for key in ("flywire", "connectome", "mutation", "selftest",
                    "verify", "chip", "ready"):
            if st8.get(key) is not None:
                L.append(f"**{key}**")
                L.append("")
                v = st8[key]
                if isinstance(v, dict):
                    L.append(_json_block(v, cap=3500))
                else:
                    L.append(f"`{_cell_md(v)}`")
                L.append("")
        extra_keys = [k for k in st8
                      if k not in ("instances", "flywire", "connectome",
                                   "mutation", "selftest", "verify",
                                   "chip", "ready", "ok",
                                   "channel_map")]
        if extra_keys:
            L.append("**Brain status (remaining keys verbatim)**")
            L.append("")
            L.append(_json_block({k: st8[k] for k in extra_keys},
                                 cap=4000))
            L.append("")
    else:
        L.append("_Brain status unavailable this pass._")
        L.append("")
    if s8.get("mutation"):
        L.append("**Live NN & mutation**")
        L.append("")
        L.append(_json_block(s8["mutation"], cap=3000))
        L.append("")
    if s8.get("channel_map"):
        L.append("**Polarity map (formula channels × populations)**")
        L.append("")
        L += _table(["Channel", "Formula", "Name"],
                    [[c.get("ch"), c.get("fid"), c.get("name")]
                     for c in s8["channel_map"]])
    if s8.get("snapshot_brain_block"):
        L.append("**Snapshot brain block (verbatim)**")
        L.append("")
        L.append(_json_block(s8["snapshot_brain_block"], cap=4000))
        L.append("")

    # §9 agents/mind ─────────────────────────────────────────────────────
    s9 = report.get("section_9_agents_mind") or {}
    L.append("## §9 AI AGENTS, MIND & Cognition")
    L.append("")
    ags = s9.get("agents_status")
    if isinstance(ags, dict):
        provs = ags.get("agents") or ags.get("providers") or []
        if provs:
            L.append("**Providers**")
            L.append("")
            rows9 = []
            if isinstance(provs, dict):
                prov_items = list(provs.items())
            else:
                prov_items = [(None, p) for p in provs]
            for pname, p in prov_items:
                if not isinstance(p, dict):
                    continue
                rows9.append([
                    pname or p.get("name") or p.get("id") or p.get("kind"),
                    p.get("model") or p.get("model_name"),
                    p.get("state") or p.get("status")
                    or p.get("available"),
                    p.get("latency_ms") or p.get("latency"),
                    str(p.get("error") or p.get("detail") or "")])
            if rows9:
                L += _table(["Provider", "Model", "State", "Latency ms",
                             "Error"], rows9)
        L.append("**Agents status (verbatim remainder)**")
        L.append("")
        L.append(_json_block(ags, cap=6000))
        L.append("")
    else:
        L.append(f"_Agents status unavailable: "
                 f"{s9.get('agents_status_note') or 'not collected'}_")
        L.append("")
    if s9.get("auditor_status") is not None:
        L.append("**Auditor (quant debugger) status**")
        L.append("")
        L.append(_json_block(s9["auditor_status"], cap=2500))
        L.append("")
    if s9.get("committee") is not None:
        L.append("**Committee votes (verbatim)**")
        L.append("")
        L.append(_json_block(s9["committee"], cap=3500))
        L.append("")
    mind = s9.get("mind") or {}
    L.append("**MIND — working memory & cognition**")
    L.append("")
    if mind.get("cognition") is not None:
        L.append(_json_block(mind["cognition"], cap=6000))
    else:
        L.append(f"- withheld: {mind.get('withheld_reason')}")
    L.append("")
    if mind.get("metacognition") is not None:
        L.append("**Metacognition (verbatim)**")
        L.append("")
        L.append(_json_block(mind["metacognition"], cap=4000))
        L.append("")

    # §10 matrices/system ────────────────────────────────────────────────
    s10 = report.get("section_10_matrices_system") or {}
    L.append("## §10 DASH BOARD Matrices, HX HISTORY, DATA STORE, "
             "SYSTEM, SETTINGS, VENUES")
    L.append("")
    cm = s10.get("continuous_wr_matrix_1h") or {}
    L.append("**CONTINUOUS WR MATRIX (1H)**")
    L.append("")
    if cm.get("available") is False:
        L.append(f"_{cm.get('note')}_")
        L.append("")
    else:
        a25 = cm.get("all25") or {}
        L.append(f"ALL25: WR@1:1 {a25.get('wr1')} WR@1.5:1 "
                 f"{a25.get('wr15')} WR@2:1 {a25.get('wr2')} "
                 f"net1 {a25.get('net1')}bp net15 {a25.get('net15')}bp "
                 f"net2 {a25.get('net2')}bp slots {a25.get('slots')} "
                 f"abst {a25.get('abst')}; generated_at "
                 f"{cm.get('generated_at')} artifact {cm.get('artifact')}")
        L.append("")
        L += _table(["Asset", "TF", "Slots", "WR@1", "WR@1.5", "WR@2",
                     "Net1 bp", "Net15 bp", "Net2 bp", "R*", "Streak"],
                    [[r.get("asset"), r.get("tf"), r.get("slots"),
                      r.get("wr1"), r.get("wr15"), r.get("wr2"),
                      r.get("net1"), r.get("net15"), r.get("net2"),
                      r.get("rstar"), r.get("streak")]
                     for r in cm.get("rows") or []
                     if isinstance(r, dict)])
        if cm.get("meta"):
            L.append("Matrix meta (verbatim):")
            L.append("")
            L.append(_json_block(cm["meta"], cap=2000))
            L.append("")
    lm = s10.get("live_settled_matrix") or {}
    L.append("**LIVE SETTLED MATRIX**")
    L.append("")
    if lm.get("available") and lm.get("cells") is not None:
        L += _table(["Asset", "TF", "n", "Settled", "W", "L", "WR",
                     "Net bp", "Streak", "Open"],
                    [[c.get("asset"), c.get("tf"), c.get("n"),
                      c.get("settled"), c.get("wins"), c.get("losses"),
                      c.get("wr"), c.get("net_bp"), c.get("streak"),
                      c.get("open")]
                     for c in lm["cells"] if isinstance(c, dict)])
    else:
        L.append(f"_{lm.get('note')}_")
        L.append("")
    bt = s10.get("backtest_intraday_ladder_15m") or {}
    L.append("**BACKTEST — INTRADAY LADDER (15M CCXT)**")
    L.append("")
    if bt.get("available") is False and bt.get("ok") is None:
        L.append(f"_{bt.get('note')}_")
        L.append("")
    else:
        L.append(_json_block(bt, cap=3500))
        L.append("")
    hx = s10.get("hx_history") or {}
    L.append("**HX HISTORY**")
    L.append("")
    L += _kv("Buckets (strictly separated)", [
        ("LIVE win/loss/skip/ungraded/rows",
         json.dumps(finite(hx.get("live_bucket") or {}), default=str)),
        ("REPLAY-SEEDED", hx.get("replay_seeded")),
        ("SIM_QUARANTINED", json.dumps(
            finite(hx.get("sim_quarantined") or {}), default=str)),
        ("settled_lifetime", hx.get("settled_lifetime")),
        ("rows_total", hx.get("rows_total")),
        ("last_settle", json.dumps(finite(hx.get("last_settle") or {}),
                                   default=str)),
        ("last_graded", json.dumps(finite(hx.get("last_graded") or {}),
                                   default=str)),
        ("why_empty", hx.get("why_empty")),
        ("learner_fanout", json.dumps(
            finite(hx.get("learner_fanout") or {}), default=str)),
    ])
    if hx.get("recent_locks"):
        L += _table(["Cell", "Lock", "Result", "Side", "Family", "Sim",
                     "TS"],
                    [[r.get("cell"), r.get("lock_id"), r.get("result"),
                      r.get("side"), r.get("family"),
                      r.get("simulated"), r.get("ts")]
                     for r in hx["recent_locks"]])
    ep = s10.get("exchange_physics") or {}
    L.append("**EXCHANGE PHYSICS**")
    L.append("")
    L.append(_json_block(ep, cap=3500))
    L.append("")
    L.append("**PROBABILITY BRANCHES**")
    L.append("")
    L.append(_json_block(s10.get("probability_branches") or {}, cap=3000))
    L.append("")
    L.append("**All SYSTEM rows (verbatim)**")
    L.append("")
    L += _table(["Row", "OK", "State", "Detail"],
                [[r.get("label"), r.get("ok"), r.get("state"),
                  r.get("detail")] for r in s10.get("system_rows") or []
                 if isinstance(r, dict)])
    L.append("**DATA STORE (app/data_lake.py)**")
    L.append("")
    L.append(_json_block(s10.get("data_store") or {}, cap=4000))
    L.append("")
    sf = s10.get("settings_flags") or {}
    L += _kv("SETTINGS (non-secret flags)", [(k, sf.get(k)) for k in sf])
    ven = s10.get("venues")
    L.append("**VENUES — market_venues probe rows (9/9)**")
    L.append("")
    if isinstance(ven, dict) and ven.get("rows") is not None:
        rows_v = ven.get("rows") or {}
        if isinstance(rows_v, dict):
            L += _table(["Venue", "Probe result"],
                        [[k, json.dumps(finite(v), default=str)]
                         for k, v in rows_v.items()])
        L.append(f"best_live={ven.get('best_live')} "
                 f"refreshing={ven.get('refreshing')} "
                 f"age_s={ven.get('age_s')} relay={ven.get('relay')}")
        L.append("")
    else:
        L.append(_json_block(ven or {}, cap=3000))
        L.append("")
    L.append("**feed.stats summary**")
    L.append("")
    fs = s10.get("feed_stats_summary") or {}
    L += _table(["Key", "Value"], [[k, fs.get(k)] for k in fs])

    # §11 log ────────────────────────────────────────────────────────────
    s11 = report.get("section_11_runtime_log") or {}
    L.append("## §11 Recent Runtime Warnings / Errors")
    L.append("")
    entries = s11.get("entries") or []
    L.append(f"_{len(entries)} entr(ies) in the in-process ring buffer "
             f"(last 50 WARNING+)._")
    L.append("")
    L.append("```text")
    L.extend(entries if entries else
             [("(ring buffer empty — no warnings "
               "or errors recorded this process)")])
    L.append("```")
    L.append("")
    L.append("---")
    L.append("_End of report. §2 is the automated self-audit; every "
             "number above is pulled from authoritative backend state "
             "at export time._")
    return "\n".join(L) + "\n"


def render_json(report: dict[str, Any]) -> str:
    return json.dumps(finite(report), ensure_ascii=False, indent=1,
                      allow_nan=False, default=str)


def render_final(report: dict[str, Any], fmt: str,
                 started_at: float | None = None) -> bytes:
    """Render + stamp generation_ms/bytes until the byte count is stable.

    ``started_at`` (perf_counter at the caller's entry) makes
    generation_ms cover collect + audit + render, which is the number
    the header owes the reader — not just the final stringify.
    """
    s0 = report.get("section_0_header") or {}
    t0 = started_at if started_at is not None else time.perf_counter()
    first = render_markdown(report) if fmt != "json" \
        else render_json(report)
    if s0.get("generation_ms") is None:
        s0["generation_ms"] = round(
            (time.perf_counter() - t0) * 1000.0, 1)
    data = first.encode("utf-8")
    for _ in range(3):
        if s0.get("bytes") == len(data):
            break
        s0["bytes"] = len(data)
        text = render_markdown(report) if fmt != "json" \
            else render_json(report)
        data = text.encode("utf-8")
    s0["bytes"] = len(data)
    return data

