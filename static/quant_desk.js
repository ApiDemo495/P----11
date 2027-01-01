// Institutional Quant Desk — live C7 Breakout Radar, 9x9 Correlation Heatmap,
// Portfolio VaR/CVaR, Zero-Drift Block-Bootstrap Risk Cone, Cross-Venue Cost
// Survival, and Forward-Only (2026-12-30+) Paper Scorecard.
// Zero extra setInterval timers (piggybacks on existing app.js refresh loop).

const _esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => (
  { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
));
const _num = (v, d = 2) => (Number.isFinite(Number(v)) ? Number(v).toFixed(d) : "—");
const _px = (v) => {
  const n = Number(v);
  if (!Number.isFinite(n) || n <= 0) return "—";
  if (n >= 1000) return n.toLocaleString("en-US", { maximumFractionDigits: 2 });
  if (n >= 10) return n.toFixed(3);
  return n.toFixed(5);
};

let _qdTab = "radar";
let _qdEquity = 10;
let _qdData = null;
let _qdLastAt = 0;
let _qdReqSeq = 0;
let _qdBound = false;

const _TAB_DEFS = [
  ["radar", "RADAR (C7)"],
  ["shield", "STRATEGIES (WR/PF)"],
  ["macro", "MACRO"],
  ["risk", "RISK / VaR"],
  ["corr", "CORR 9×9"],
  ["cone", "CONE (MC)"],
  ["venues", "VENUES"],
  ["forward", "FORWARD"],
];

function _corrColor(val) {
  const v = Math.max(-1, Math.min(1, Number(val) || 0));
  if (v >= 0) {
    const a = (0.12 + 0.65 * v).toFixed(2);
    return `rgba(240,56,90,${a})`;
  }
  const a = (0.12 + 0.65 * (-v)).toFixed(2);
  return `rgba(34,201,138,${a})`;
}

function _renderRadar(c7) {
  if (!c7 || !c7.ok) {
    return `<div class="dim" style="padding:8px 0">${_esc((c7 && c7.reason) || "C7 radar unavailable (needs ≥760 futures_um 1h bars).")}</div>`;
  }
  const v6 = c7.verified_6y || {};
  const r1 = v6.rr_1to1 || {};
  const r2 = v6.rr_2to1 || {};
  const rows = (c7.items || []).map((it) => {
    const st = it.state || "WAIT";
    const col = st === "LONG_BREAKOUT" ? "#22c98a" : st === "SHORT_BREAKOUT" ? "#f0385a" : st.startsWith("WATCH_") ? "#f59e0b" : "#94a3b8";
    const lad = it.ladder
      ? `<span style="white-space:nowrap">SL ${_px(it.ladder.sl)} · 1R ${_px(it.ladder.tp_1to1)} · 2R ${_px(it.ladder.tp_2to1)}</span>`
      : `<span class="dim">20d H ${_px(it.dh20d)} / L ${_px(it.dl20d)}</span>`;
    const barW = Math.max(0, Math.min(100, Number(it.readiness_pct) || 0));
    const eligTxt = (it.eligibility && it.eligibility.badge) ? it.eligibility.badge : "—";
    return `<tr style="border-top:1px solid #1e293b">
      <td style="padding:4px 5px"><b>${_esc(it.asset)}</b></td>
      <td style="padding:4px 5px;color:${col};font-weight:700;font-size:10px">${_esc(st.replace("_", " "))}</td>
      <td style="padding:4px 5px">
        <div style="display:flex;align-items:center;gap:4px">
          <div style="width:40px;height:6px;background:#0f172a;border-radius:3px;overflow:hidden"><div style="width:${barW}%;height:100%;background:${col}"></div></div>
          <span>${_num(barW, 0)}%</span>
        </div>
      </td>
      <td style="padding:4px 5px;color:${Number(it.of_24_z) >= 1.5 ? "#22c98a" : Number(it.of_24_z) <= -1.5 ? "#f0385a" : "#cbd5e1"}">${Number(it.of_24_z) >= 0 ? "+" : ""}${_num(it.of_24_z, 2)}</td>
      <td style="padding:4px 5px;color:${Number(it.ker72) > 0.3 ? "#22c98a" : "#94a3b8"}">${_num(it.ker72, 2)}</td>
      <td style="padding:4px 5px;font-size:10px">${lad}</td>
      <td style="padding:4px 5px;font-size:9.5px" class="dim">${_esc(eligTxt)}</td>
    </tr>`;
  }).join("");
  return `<div style="font-size:10px;color:#94a3b8;margin-bottom:5px;line-height:1.4">
      <b style="color:#e2e8f0">${_esc(c7.strategy)}</b> · <span style="color:#f59e0b;font-weight:700">${_esc(c7.status_badge)}</span><br/>
      6Y Causal (n_trials=56, 12–14bp+8h fund): <b>1:1</b> ${_num(r1.wr_pct, 1)}% WR (PF ${_num(r1.pf, 2)}, MDD ${_num(r1.mdd_pct, 1)}%, n=${r1.n || 0}) · <b>2:1</b> ${_num(r2.wr_pct, 1)}% WR (PF ${_num(r2.pf, 2)}, MDD ${_num(r2.mdd_pct, 1)}%, n=${r2.n || 0})
    </div>
    <div style="overflow-x:auto">
      <table style="width:100%;border-collapse:collapse;font-size:10.5px;min-width:520px">
        <thead><tr style="color:#64748b;text-align:left">
          <th style="padding:3px 5px">Asset</th><th style="padding:3px 5px">State</th><th style="padding:3px 5px">Ready</th>
          <th style="padding:3px 5px">OF24 Z</th><th style="padding:3px 5px">KER72</th><th style="padding:3px 5px">Levels / Trigger</th><th style="padding:3px 5px">$${_qdEquity} Fit</th>
        </tr></thead><tbody>${rows}</tbody>
      </table>
    </div>`;
}

function _kpi(label, val, sub, color = "#e2e8f0") {
  const vs = String(val == null ? "—" : val);
  const fsz = vs.length > 14 ? "9.5px" : vs.length > 9 ? "11px" : "13px";
  return `<div style="background:#0f172a;border:1px solid #1e293b;border-radius:6px;padding:6px 8px;min-width:0;overflow:hidden">
    <div style="font-size:9.5px;color:#64748b;text-transform:uppercase">${_esc(label)}</div>
    <div style="font-size:${fsz};font-weight:700;color:${color};margin-top:1px;line-height:1.25;overflow-wrap:anywhere">${_esc(vs)}</div>
    <div style="font-size:9.5px;color:#94a3b8;overflow-wrap:anywhere">${_esc(sub)}</div>
  </div>`;
}

function _fmtUsdB(v) {
  const n = Number(v);
  if (!Number.isFinite(n) || n <= 0) return "—";
  if (n >= 1e12) return `$${(n / 1e12).toFixed(2)}T`;
  if (n >= 1e9) return `$${(n / 1e9).toFixed(1)}B`;
  return `$${(n / 1e6).toFixed(0)}M`;
}

function _renderShield(sh) {
  if (!sh || !sh.ok) {
    return `<div class="dim" style="padding:8px 0">SHIELD low-MDD sleeve unavailable (needs lake.db funding rows).</div>`;
  }
  const cRows = (sh.carry_items || []).map((it) => {
    const col = it.state === "ARM_CARRY" ? "#22c98a" : it.state === "EXIT_WAIT_CASH" ? "#f0385a" : "#94a3b8";
    return `<tr style="border-top:1px solid #1e293b">
      <td style="padding:4px 5px"><b>${_esc(it.asset)}</b></td>
      <td style="padding:4px 5px;color:${col};font-weight:700;font-size:10px">${_esc(it.state.replace(/_/g, " "))}</td>
      <td style="padding:4px 5px">${Number(it.funding_7d_ann_pct) >= 0 ? "+" : ""}${_num(it.funding_7d_ann_pct, 2)}%</td>
      <td style="padding:4px 5px">${_num(it.latest_8h_bps, 2)} bp</td>
      <td style="padding:4px 5px;font-size:9.5px" class="dim">${_esc(it.eligibility)}</td>
    </tr>`;
  }).join("");
  const sRows = (sh.spectrum || []).map((sp) => {
    const isHi = sp.risk_band === "HIGH MDD";
    const mCol = sp.mdd_pct >= -6 ? "#22c98a" : sp.mdd_pct >= -18 ? "#38bdf8" : isHi ? "#f0385a" : "#f59e0b";
    const wrTxt = sp.wr_pct == null ? "—" : `${_num(sp.wr_pct, 1)}%${sp.n_trades ? ` (${sp.n_trades})` : ""}`;
    const pfTxt = sp.pf == null ? "—" : _num(sp.pf, 2);
    const netTxt = sp.net_6y_pct != null ? `${Number(sp.net_6y_pct) >= 0 ? "+" : ""}${_num(sp.net_6y_pct, 0)}%` : "—";
    const bandCol = sp.risk_band === "BALANCED" ? "#22c98a" : sp.risk_band === "HIGH WR" ? "#38bdf8" : sp.risk_band === "GROWTH" ? "#a78bfa" : isHi ? "#f0385a" : "#94a3b8";
    return `<tr style="border-top:1px solid #1e293b">
      <td style="padding:4px 5px"><b>${_esc(sp.id)}</b><div style="font-size:8.5px;color:${bandCol}">${_esc(sp.risk_band)} · ${_esc(sp.role)}</div></td>
      <td style="padding:4px 5px;font-weight:700;white-space:nowrap">${_esc(wrTxt)}</td>
      <td style="padding:4px 5px;font-weight:700;color:${Number(sp.pf) >= 1.6 ? "#22c98a" : "#e2e8f0"}">${_esc(pfTxt)}</td>
      <td style="padding:4px 5px;white-space:nowrap"><b>${_esc(netTxt)}</b> <span class="dim" style="font-size:9px">($${_num(sp.eq_10_6y, 2)})</span></td>
      <td style="padding:4px 5px;color:${Number(sp.oos_25_26_pct) >= 0 ? "#22c98a" : "#f0385a"}">${Number(sp.oos_25_26_pct) >= 0 ? "+" : ""}${_num(sp.oos_25_26_pct, 1)}%</td>
      <td style="padding:4px 5px;color:${mCol};font-weight:700">${_num(sp.mdd_pct, 1)}%</td>
      <td style="padding:4px 5px">${_num(sp.sharpe, 2)}</td>
    </tr>`;
  }).join("");
  return `<div style="font-size:10px;color:#94a3b8;margin-bottom:6px;line-height:1.4">
      <b style="color:#e2e8f0">6Y Strategy Leaderboard — Real Risk vs Reward (2021–2026, n_trials=${sh.n_trials_total || 82})</b><br/>
      All rows: exact <code>cash+unreal</code> MTM, 12–14 bp RT (32 bp carry pair) + exact 8h funding. Trading carries real drawdown; MDD is always ≤ 0%.<br/>
      <b>C7 Macro Gate:</b> ${_esc(sh.c7_macro_gate)}
    </div>
    <div style="overflow-x:auto;margin-bottom:8px"><table style="width:100%;border-collapse:collapse;font-size:10px;min-width:540px">
      <thead><tr style="color:#64748b;text-align:left"><th style="padding:3px 5px">Strategy</th><th style="padding:3px 5px">WR% (n)</th><th style="padding:3px 5px">PF</th><th style="padding:3px 5px">6Y Net ($10→)</th><th style="padding:3px 5px">OOS 25–26</th><th style="padding:3px 5px">MDD</th><th style="padding:3px 5px">Sh</th></tr></thead>
      <tbody>${sRows}</tbody>
    </table></div>
    <div style="font-size:10px;color:#94a3b8;margin-bottom:3px"><b>Optional Carry Sleeve — Live Spot–Perp Funding (enter ≥ +${_num(sh.enter_ann_pct, 0)}% ann.)</b></div>
    <div style="overflow-x:auto"><table style="width:100%;border-collapse:collapse;font-size:10px;min-width:360px">
      <thead><tr style="color:#64748b;text-align:left"><th style="padding:3px 5px">Asset</th><th style="padding:3px 5px">State</th><th style="padding:3px 5px">7d Ann</th><th style="padding:3px 5px">Last 8h</th><th style="padding:3px 5px">Fit</th></tr></thead>
      <tbody>${cRows}</tbody>
    </table></div>
    <div class="dim" style="font-size:9px;margin-top:4px">${_esc(sh.caveat || "")}</div>`;
}

function _renderMacro(macro) {
  if (!macro || !macro.ok) {
    return `<div class="dim" style="padding:8px 0">${_esc((macro && macro.reason) || "Macro data unavailable — run scripts/ingest_macro_data.py.")}</div>`;
  }
  const s = macro.series || {};
  const g = macro.global || {};
  const liqCol = macro.liquidity_regime === "EXPANDING" ? "#22c98a" : macro.liquidity_regime === "CONTRACTING" ? "#f0385a" : "#f59e0b";
  const macCol = macro.macro_regime === "RISK_ON" ? "#22c98a" : macro.macro_regime === "RISK_OFF" ? "#f0385a" : "#f59e0b";
  const rowDefs = [
    ["stablecoin_mcap_usd", (v) => _fmtUsdB(v)],
    ["defi_tvl_usd", (v) => _fmtUsdB(v)],
    ["dxy_broad", (v) => _num(v, 2)],
    ["us10y_yield", (v) => `${_num(v, 2)}%`],
    ["vix", (v) => _num(v, 2)],
    ["hy_spread", (v) => `${_num(v, 2)}%`],
    ["fedfunds", (v) => `${_num(v, 2)}%`],
    ["fng_index", (v) => `${_num(v, 0)}/100`],
  ];
  const rows = rowDefs.map(([k, fmt]) => {
    const it = s[k] || {};
    const d30 = it.delta_30d == null ? "—" : `${Number(it.delta_30d) >= 0 ? "+" : ""}${_num(it.delta_30d, it.delta_kind === "abs" ? 2 : 1)}${it.delta_kind === "abs" ? "" : "%"}`;
    const stCol = it.stale ? "#f0385a" : "#22c98a";
    return `<tr style="border-top:1px solid #1e293b">
      <td style="padding:4px 5px">${_esc(it.label || k)} <span class="dim" style="font-size:9px">(${_esc(it.source || "?")}, lag ${it.lag_days ?? "?"}d)</span></td>
      <td style="padding:4px 5px;font-weight:700">${_esc(it.value == null ? "—" : fmt(it.value))}</td>
      <td style="padding:4px 5px">${_esc(d30)}</td>
      <td style="padding:4px 5px;color:${stCol};font-size:9.5px">${_esc(it.asof_day || "—")}${it.stale ? " STALE" : ""}</td>
    </tr>`;
  }).join("");
  return `<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(108px,1fr));gap:6px;margin-bottom:8px">
      ${_kpi("Liquidity", macro.liquidity_regime || "UNKNOWN", "DefiLlama Δ30d", liqCol)}
      ${_kpi("Macro Regime", macro.macro_regime || "UNKNOWN", "FRED DXY / VIX / HY", macCol)}
      ${_kpi("BTC.D", g.btc_dominance_pct != null ? `${_num(g.btc_dominance_pct, 1)}%` : "—", g.eth_dominance_pct != null ? `ETH.D ${_num(g.eth_dominance_pct, 1)}%` : "CoinGecko global", "#38bdf8")}
      ${_kpi("Crypto Mcap", _fmtUsdB(g.total_mcap_usd), g.mcap_change_24h_pct != null ? `24h ${Number(g.mcap_change_24h_pct) >= 0 ? "+" : ""}${_num(g.mcap_change_24h_pct, 1)}%` : "—", "#e2e8f0")}
    </div>
    <div style="overflow-x:auto">
      <table style="width:100%;border-collapse:collapse;font-size:10px;min-width:420px">
        <thead><tr style="color:#64748b;text-align:left"><th style="padding:3px 5px">Series</th><th style="padding:3px 5px">Value</th><th style="padding:3px 5px">Δ30d</th><th style="padding:3px 5px">As Of</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    <div class="dim" style="font-size:9.5px;margin-top:4px">${_esc(macro.display_only_note || "")}</div>`;
}

function _renderRisk(risk, eq) {
  if (!risk || !risk.ok) {
    return `<div class="dim" style="padding:8px 0">${_esc((risk && risk.reason) || "Insufficient aligned futures_um history.")}</div>`;
  }
  const p = risk.parametric || {};
  const e = risk.empirical || {};
  return `<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(108px,1fr));gap:6px;margin-bottom:8px">
      ${_kpi("95% 24h VaR", `${_num(risk.var_95_24h_pct, 2)}%`, `$${_num(risk.var_95_24h_usd, 2)} on $${eq}`, "#f59e0b")}
      ${_kpi("95% 24h CVaR", `${_num(risk.cvar_95_24h_pct, 2)}%`, `$${_num(risk.cvar_95_24h_usd, 2)} tail loss`, "#f0385a")}
      ${_kpi("Eff. Bets N_eff", _num(risk.effective_bets_neff, 2), `of ${(risk.assets || []).length} assets`, "#38bdf8")}
      ${_kpi("Avg Pair Corr", _num(risk.avg_pairwise_corr, 2), `max ${_num(risk.max_pairwise_corr, 2)}`, Number(risk.avg_pairwise_corr) > 0.75 ? "#f59e0b" : "#22c98a")}
      ${_kpi("Div. Ratio", `${_num(risk.diversification_ratio, 2)}×`, "indep / corr vol", "#22c98a")}
      ${_kpi("Ann. Port Vol", `${_num(risk.ann_vol_pct, 1)}%`, `24h ${_num(risk.vol_24h_pct, 2)}%`, "#e2e8f0")}
    </div>
    <div style="overflow-x:auto">
      <table style="width:100%;border-collapse:collapse;font-size:10.5px">
        <thead><tr style="color:#64748b;text-align:left"><th style="padding:3px 5px">Method (${risk.window_hours}h window)</th><th style="padding:3px 5px">VaR 95%</th><th style="padding:3px 5px">VaR 99%</th><th style="padding:3px 5px">CVaR 95%</th></tr></thead>
        <tbody>
          <tr style="border-top:1px solid #1e293b"><td style="padding:4px 5px">Parametric Gaussian</td><td style="padding:4px 5px">${_num(p.var95_pct, 2)}%</td><td style="padding:4px 5px">${_num(p.var99_pct, 2)}%</td><td style="padding:4px 5px">${_num(p.cvar95_pct, 2)}%</td></tr>
          <tr style="border-top:1px solid #1e293b"><td style="padding:4px 5px">Historical Replay (${e.days || 0}d)</td><td style="padding:4px 5px">${_num(e.var95_pct, 2)}%</td><td style="padding:4px 5px">${_num(e.var99_pct, 2)}%</td><td style="padding:4px 5px">${_num(e.cvar95_pct, 2)}%</td></tr>
        </tbody>
      </table>
    </div>
    <div class="dim" style="font-size:9.5px;margin-top:4px">Weights basis: ${_esc(risk.weights_mode)} · explicit market='futures_um'</div>`;
}

function _renderCorr(risk) {
  if (!risk || !risk.ok || !Array.isArray(risk.assets)) {
    return `<div class="dim" style="padding:8px 0">Correlation matrix unavailable.</div>`;
  }
  const assets = risk.assets;
  const mat = risk.matrix || [];
  const head = `<tr><th style="padding:2px"></th>${assets.map((a) => `<th style="padding:2px 3px;font-size:9px;color:#94a3b8">${_esc(a)}</th>`).join("")}</tr>`;
  const body = assets.map((a, i) => {
    const cells = (mat[i] || []).map((v, j) => {
      const bg = i === j ? "#1e293b" : _corrColor(v);
      const txt = i === j ? "1.00" : _num(v, 2);
      return `<td style="padding:3px 2px;text-align:center;background:${bg};color:#f8fafc;font-size:9px;border:1px solid #020617">${txt}</td>`;
    }).join("");
    return `<tr><td style="padding:2px 4px;font-size:9.5px;font-weight:700;color:#cbd5e1">${_esc(a)}</td>${cells}</tr>`;
  }).join("");
  return `<div style="font-size:10px;color:#94a3b8;margin-bottom:4px">Real ${risk.window_hours}h aligned log-return Pearson correlation · N_eff = <b>${_num(risk.effective_bets_neff, 2)}</b></div>
    <div style="overflow-x:auto"><table style="border-collapse:collapse;width:100%;min-width:320px">${head}${body}</table></div>`;
}

function _renderCone(cone) {
  if (!cone || !cone.ok) {
    return `<div class="dim" style="padding:8px 0">${_esc((cone && cone.reason) || "Bootstrap cone unavailable.")}</div>`;
  }
  const W = 340, H = 136, PL = 36, PR = 10, PT = 10, PB = 20;
  const allVals = [...cone.p05, ...cone.p95];
  const mn = Math.min(...allVals) * 0.95;
  const mx = Math.max(...allVals) * 1.05;
  const span = Math.max(mx - mn, 1e-6);
  const days = cone.days || [];
  const xAt = (i) => PL + (i / Math.max(1, days.length - 1)) * (W - PL - PR);
  const yAt = (v) => PT + (1 - (v - mn) / span) * (H - PT - PB);
  const poly = (lo, hi) => {
    const top = hi.map((v, i) => `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(" ");
    const bot = lo.map((v, i) => `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).reverse().join(" ");
    return `${top} ${bot}`;
  };
  const line = (arr) => arr.map((v, i) => `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(" ");
  return `<div style="font-size:10px;color:#94a3b8;margin-bottom:4px">${_esc(cone.label)} · ${cone.n_paths} paths · ${cone.horizon_days}d · seed ${cone.seed}</div>
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:520px;height:auto;background:#020617;border:1px solid #1e293b;border-radius:6px;display:block">
      <polygon points="${poly(cone.p05, cone.p95)}" fill="rgba(56,189,248,0.14)" />
      <polygon points="${poly(cone.p25, cone.p75)}" fill="rgba(56,189,248,0.28)" />
      <polyline points="${line(cone.p50)}" fill="none" stroke="#38bdf8" stroke-width="1.8" />
      <polyline points="${line(cone.p05)}" fill="none" stroke="#f0385a" stroke-width="1" stroke-dasharray="3,2" />
      <polyline points="${line(cone.p95)}" fill="none" stroke="#22c98a" stroke-width="1" stroke-dasharray="3,2" />
      <text x="${PL - 4}" y="${PT + 8}" fill="#94a3b8" font-size="9" text-anchor="end">$${_num(mx, 0)}</text>
      <text x="${PL - 4}" y="${H - PB}" fill="#94a3b8" font-size="9" text-anchor="end">$${_num(mn, 0)}</text>
      <text x="${PL}" y="${H - 5}" fill="#64748b" font-size="9">D0</text>
      <text x="${W - PR}" y="${H - 5}" fill="#64748b" font-size="9" text-anchor="end">D${cone.horizon_days}</text>
    </svg>
    <div style="display:flex;gap:10px;flex-wrap:wrap;font-size:10px;color:#cbd5e1;margin-top:5px">
      <span>P(DD≤-15%): <b style="color:#f59e0b">${_num(cone.prob_dd_15_pct, 1)}%</b></span>
      <span>P(DD≤-25%): <b style="color:#f0385a">${_num(cone.prob_dd_25_pct, 1)}%</b></span>
      <span>Median MDD: <b>${_num(cone.median_mdd_pct, 1)}%</b></span>
      <span>5th pct MDD: <b style="color:#f0385a">${_num(cone.worst_5pct_mdd_pct, 1)}%</b></span>
    </div>`;
}

function _renderVenues(rows) {
  if (!Array.isArray(rows) || !rows.length) {
    return `<div class="dim">No venue profiles returned.</div>`;
  }
  const body = rows.map((r) => {
    const fmtBp = (v) => (v == null ? `<span class="dim">n/a</span>` : `<span style="color:${Number(v) > 0 ? "#22c98a" : "#f0385a"};font-weight:700">${Number(v) > 0 ? "+" : ""}${_num(v, 1)}</span>`);
    return `<tr style="border-top:1px solid #1e293b">
      <td style="padding:4px 5px"><b>${_esc(r.venue_id)}</b><br/><span class="dim" style="font-size:9px">${_esc(r.label)}</span></td>
      <td style="padding:4px 5px">${_num(r.rt_bps, 1)} bp</td>
      <td style="padding:4px 5px">${_num(r.est_5d_swap_bps, 1)} bp</td>
      <td style="padding:4px 5px">${fmtBp(r.c7_1to1_net_bp)}</td>
      <td style="padding:4px 5px">${fmtBp(r.c7_2to1_net_bp)}</td>
      <td style="padding:4px 5px">${fmtBp(r.paxg_spot_net_bp)}</td>
    </tr>`;
  }).join("");
  return `<div style="font-size:10px;color:#94a3b8;margin-bottom:4px">Est. net bps/trade vs 6Y historical gross expectancy (5d avg hold swap lens).</div>
    <div style="overflow-x:auto"><table style="width:100%;border-collapse:collapse;font-size:10.5px;min-width:440px">
      <thead><tr style="color:#64748b;text-align:left"><th style="padding:3px 5px">Venue</th><th style="padding:3px 5px">RT Cost</th><th style="padding:3px 5px">5d Swap</th><th style="padding:3px 5px">C7 1:1</th><th style="padding:3px 5px">C7 2:1</th><th style="padding:3px 5px">PAXG LO</th></tr></thead>
      <tbody>${body}</tbody>
    </table></div>`;
}

function _renderForward(fw, cap) {
  const f = fw || {};
  const statusCol = f.status === "ACTIVE_FORWARD" ? "#22c98a" : "#94a3b8";
  const capRows = (cap || []).map((r) => `<tr style="border-top:1px solid #1e293b">
      <td style="padding:4px 5px"><b>$${r.equity_usdt}</b></td>
      <td style="padding:4px 5px;font-size:9.5px">${_esc(r.mode)}</td>
      <td style="padding:4px 5px">$${_num(r.slot_budget_4, 2)}</td>
      <td style="padding:4px 5px;font-size:9.5px" class="dim">${_esc(r.status)}</td>
    </tr>`).join("");
  const recent = (f.recent || []).length
    ? f.recent.map((r) => `<tr style="border-top:1px solid #1e293b">
        <td style="padding:3px 5px">${_esc(r.symbol)} ${_esc(r.side)}</td>
        <td style="padding:3px 5px">${_px(r.entry)} → ${_px(r.exit_px)}</td>
        <td style="padding:3px 5px;color:${Number(r.pnl_bps) >= 0 ? "#22c98a" : "#f0385a"}">${Number(r.pnl_bps) >= 0 ? "+" : ""}${_num(r.pnl_bps, 1)} bp ($${_num(r.pnl_usd, 3)})</td>
      </tr>`).join("")
    : `<tr><td colspan="3" class="dim" style="padding:5px">No settled forward trades yet since ${_esc(f.start_utc || "2026-12-30")} (never fabricated).</td></tr>`;
  return `<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(96px,1fr));gap:6px;margin-bottom:8px">
      ${_kpi("Status", f.status || "PENDING", "sole untouched OOS", statusCol)}
      ${_kpi("Closed", String(f.closed_count || 0), `${f.wins || 0}W / ${f.losses || 0}L`, "#e2e8f0")}
      ${_kpi("Win Rate", f.win_rate_pct == null ? "—" : `${_num(f.win_rate_pct, 1)}%`, `${f.open_count || 0} open`, "#38bdf8")}
      ${_kpi("Net PnL", `$${_num(f.realized_pnl_usd, 3)}`, `fees $${_num(f.fees_usd, 3)}`, Number(f.realized_pnl_usd || 0) >= 0 ? "#22c98a" : "#f0385a")}
    </div>
    <div style="font-size:10px;color:#94a3b8;margin-bottom:3px"><b>Forward Paper Trades (2026-12-30+)</b></div>
    <div style="overflow-x:auto;margin-bottom:8px"><table style="width:100%;border-collapse:collapse;font-size:10px">${recent}</table></div>
    <div style="font-size:10px;color:#94a3b8;margin-bottom:3px"><b>Capital Feasibility (Binance USD-M + Spot Filters)</b></div>
    <div style="overflow-x:auto"><table style="width:100%;border-collapse:collapse;font-size:10px">
      <thead><tr style="color:#64748b;text-align:left"><th style="padding:3px 5px">Eq</th><th style="padding:3px 5px">Mode</th><th style="padding:3px 5px">Slot/4</th><th style="padding:3px 5px">Constraint</th></tr></thead>
      <tbody>${capRows}</tbody>
    </table></div>`;
}

function _paint(host) {
  if (!host) return;
  const d = _qdData;
  const tabBtns = _TAB_DEFS.map(([id, lbl]) => {
    const active = id === _qdTab;
    return `<button type="button" data-qd-tab="${id}" style="padding:3px 7px;font-size:10px;border-radius:4px;border:1px solid ${active ? "#38bdf8" : "#1e293b"};background:${active ? "rgba(56,189,248,0.16)" : "#0f172a"};color:${active ? "#38bdf8" : "#94a3b8"};cursor:pointer;white-space:nowrap">${_esc(lbl)}</button>`;
  }).join("");
  const eqBtns = [10, 100, 250, 500].map((v) => {
    const active = v === _qdEquity;
    return `<button type="button" data-qd-eq="${v}" style="padding:2px 6px;font-size:9.5px;border-radius:4px;border:1px solid ${active ? "#22c98a" : "#1e293b"};background:${active ? "rgba(34,201,138,0.16)" : "#0f172a"};color:${active ? "#22c98a" : "#64748b"};cursor:pointer">$${v}</button>`;
  }).join("");
  let bodyHtml = `<div class="dim" style="padding:6px 0">Loading Quant Desk analytics…</div>`;
  if (d && d.ok) {
    if (_qdTab === "radar") bodyHtml = _renderRadar(d.c7_radar);
    else if (_qdTab === "shield") bodyHtml = _renderShield(d.shield);
    else if (_qdTab === "macro") bodyHtml = _renderMacro(d.macro);
    else if (_qdTab === "risk") bodyHtml = _renderRisk(d.risk, d.equity_usdt || _qdEquity);
    else if (_qdTab === "corr") bodyHtml = _renderCorr(d.risk);
    else if (_qdTab === "cone") bodyHtml = _renderCone(d.bootstrap_cone);
    else if (_qdTab === "venues") bodyHtml = _renderVenues(d.venue_survival);
    else if (_qdTab === "forward") bodyHtml = _renderForward(d.forward_scorecard, d.capital_table);
  } else if (d && d.error) {
    bodyHtml = `<div class="dim" style="padding:6px 0;color:#f59e0b">Quant Desk unavailable: ${_esc(d.error)}</div>`;
  }
  const activeBrk = (d && d.c7_radar) ? d.c7_radar.active_breakouts || 0 : 0;
  const nEffTxt = (d && d.risk && d.risk.ok) ? `N_eff ${_num(d.risk.effective_bets_neff, 1)}` : "";
  host.innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px">
      <div style="font-size:11px"><b>INSTITUTIONAL QUANT DESK</b> <span class="dim">${activeBrk} live breakouts${nEffTxt ? " · " + nEffTxt : ""}</span></div>
      <div style="display:flex;gap:4px;align-items:center;flex-wrap:wrap"><span class="dim" style="font-size:9.5px">EQ:</span>${eqBtns}</div>
    </div>
    <div style="display:flex;gap:4px;overflow-x:auto;padding-bottom:5px;margin-bottom:5px;border-bottom:1px solid #1e293b">${tabBtns}</div>
    <div>${bodyHtml}</div>`;
}

export async function loadQuantDesk(anchorEl, { force = false } = {}) {
  if (!anchorEl) return;
  let host = document.getElementById("quant-desk-panel");
  if (!host && anchorEl.parentNode) {
    host = document.createElement("div");
    host.id = "quant-desk-panel";
    host.style.cssText = "margin-top:10px;padding:10px;background:#0b1220;border:1px solid #1e293b;border-radius:8px;overflow:hidden";
    anchorEl.parentNode.appendChild(host);
  }
  if (!host) return;
  if (!_qdBound) {
    _qdBound = true;
    host.addEventListener("click", (ev) => {
      const tb = ev.target && ev.target.closest ? ev.target.closest("[data-qd-tab]") : null;
      if (tb) {
        _qdTab = tb.getAttribute("data-qd-tab") || "radar";
        _paint(host);
        return;
      }
      const eb = ev.target && ev.target.closest ? ev.target.closest("[data-qd-eq]") : null;
      if (eb) {
        const nextEq = Number(eb.getAttribute("data-qd-eq")) || 10;
        if (nextEq !== _qdEquity) {
          _qdEquity = nextEq;
          _qdLastAt = 0;
          loadQuantDesk(anchorEl, { force: true });
        }
      }
    });
  }
  const now = Date.now();
  if (!force && _qdData && (now - _qdLastAt) < 45_000) {
    _paint(host);
    return;
  }
  const seq = ++_qdReqSeq;
  _paint(host);
  try {
    const res = await fetch(`/api/portfolio/advanced?equity=${encodeURIComponent(_qdEquity)}`);
    if (seq !== _qdReqSeq) return;
    if (!res.ok) {
      _qdData = { ok: false, error: `HTTP ${res.status}` };
    } else {
      _qdData = await res.json();
      _qdLastAt = Date.now();
    }
  } catch (err) {
    if (seq !== _qdReqSeq) return;
    _qdData = { ok: false, error: err && err.message ? err.message : "network error" };
  }
  _paint(host);
}
