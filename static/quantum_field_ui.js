// Unified Market Field UI (Ψ FIELD) — lean synthesis of:
//   1. Crowd Emotion (OrderFlow Z, Funding Crowding Z, Panic Pulse, Display F&G)
//   2. Market Hedge / Liquidity (Basis, Carry 7d Ann, DefiLlama SC/TVL, FRED DXY/VIX/10Y/HY)
//   3. Quantum-Inspired 3-State Superposition (|BULL>, |BEAR>, |CHOP>, Interference I, Entropy S)
// Zero extra setInterval timers; mobile-first 390px layout.

const _e = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => (
  { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
));
const _n = (v, d = 2) => (Number.isFinite(Number(v)) ? Number(v).toFixed(d) : "—");
const _p = (v) => {
  const n = Number(v);
  if (!Number.isFinite(n) || n <= 0) return "—";
  if (n >= 1000) return n.toLocaleString("en-US", { maximumFractionDigits: 2 });
  if (n >= 10) return n.toFixed(3);
  return n.toFixed(5);
};

let _qfReqSeq = 0;

function _bar(label, prob, amp, color) {
  const pct = Math.max(0, Math.min(100, (Number(prob) || 0) * 100));
  return `<div style="margin-bottom:6px">
    <div style="display:flex;justify-content:space-between;font-size:10.5px;margin-bottom:2px">
      <b style="color:${color}">${_e(label)}</b>
      <span>${_n(pct, 1)}% <span class="dim">|amp| ${_n(amp, 3)}</span></span>
    </div>
    <div style="height:8px;background:#0f172a;border-radius:4px;overflow:hidden;border:1px solid #1e293b">
      <div style="width:${pct.toFixed(1)}%;height:100%;background:${color}"></div>
    </div>
  </div>`;
}

function _card(title, val, sub, color = "#e2e8f0") {
  return `<div style="background:#0f172a;border:1px solid #1e293b;border-radius:6px;padding:7px 9px;min-width:0;overflow:hidden">
    <div style="font-size:9.5px;color:#64748b;text-transform:uppercase">${_e(title)}</div>
    <div style="font-size:12.5px;font-weight:700;color:${color};margin-top:2px;overflow-wrap:anywhere">${_e(val)}</div>
    <div style="font-size:9.5px;color:#94a3b8;overflow-wrap:anywhere">${_e(sub)}</div>
  </div>`;
}

export async function loadQuantumFieldView(symbol = "BTC") {
  const host = document.getElementById("field-root");
  if (!host) return;
  const seq = ++_qfReqSeq;
  if (!host.dataset.qfLoaded) {
    host.innerHTML = `<div class="dim pad">Computing live Market Field (|ψ⟩ = α|BULL⟩ + β|BEAR⟩ + γ|CHOP⟩)…</div>`;
  }
  let d;
  try {
    const r = await fetch(`/api/field/state?symbol=${encodeURIComponent(symbol)}`);
    if (seq !== _qfReqSeq) return;
    if (!r.ok) {
      host.innerHTML = `<div class="panel"><div class="dim pad">Field unavailable (HTTP ${r.status}).</div></div>`;
      return;
    }
    d = await r.json();
  } catch (err) {
    if (seq !== _qfReqSeq) return;
    host.innerHTML = `<div class="panel"><div class="dim pad">Field error: ${_e(err && err.message || err)}</div></div>`;
    return;
  }
  if (!d || !d.ok || !d.focus) {
    host.innerHTML = `<div class="panel"><div class="dim pad">Insufficient futures_um history (need ≥760 1h bars in lake.db).</div></div>`;
    return;
  }
  host.dataset.qfLoaded = "1";
  const f = d.focus;
  const fl = f.field || {};
  const em = f.emotion || {};
  const hg = f.hedge || {};
  const mac = d.macro || {};
  const amp = fl.amplitudes || {};
  const stCol = fl.state === "COLLAPSED_BULL" ? "#22c98a" : fl.state === "COLLAPSED_BEAR" ? "#f0385a" : "#f59e0b";
  const intCol = fl.interference_label === "CONSTRUCTIVE" ? "#22c98a" : fl.interference_label === "DESTRUCTIVE" ? "#f0385a" : "#94a3b8";

  // SVG Interference Phasor Wheel
  const rad = Math.acos(Math.max(-1, Math.min(1, Number(fl.interference) || 0)));
  const x2 = 52 + 34 * Math.cos(rad);
  const y2 = 52 - 34 * Math.sin(rad);
  const svg = `<svg viewBox="0 0 104 104" width="96" height="96" style="display:block;flex-shrink:0">
    <circle cx="52" cy="52" r="38" fill="#0b1220" stroke="#1e293b" stroke-width="1.5"/>
    <circle cx="52" cy="52" r="34" fill="none" stroke="#334155" stroke-dasharray="2 3"/>
    <line x1="52" y1="52" x2="86" y2="52" stroke="#38bdf8" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="52" y1="52" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${intCol}" stroke-width="2.5" stroke-linecap="round"/>
    <circle cx="52" cy="52" r="3" fill="#e2e8f0"/>
    <text x="52" y="99" text-anchor="middle" fill="#94a3b8" font-size="8">PHASE ALIGN</text>
  </svg>`;

  // 6Y backtest summary rows if generated
  const v6 = d.verified_6y || {};
  const v6Rows = Object.entries(v6.results || {}).map(([name, m]) => {
    const netPct = m.net_6y_pct != null ? `${Number(m.net_6y_pct) >= 0 ? "+" : ""}${_n(m.net_6y_pct, 1)}%` : "—";
    return `<tr style="border-top:1px solid #1e293b">
      <td style="padding:4px 5px"><b>${_e(name)}</b></td>
      <td style="padding:4px 5px">${_n(m.wr_pct, 1)}% (${m.n_trades || 0})</td>
      <td style="padding:4px 5px">${_n(m.pf, 2)}</td>
      <td style="padding:4px 5px">${_e(netPct)} ($${_n(m.eq_10_full, 2)})</td>
      <td style="padding:4px 5px;color:${Number(m.oos_ret_pct) >= 0 ? "#22c98a" : "#f0385a"}">${Number(m.oos_ret_pct) >= 0 ? "+" : ""}${_n(m.oos_ret_pct, 1)}%</td>
      <td style="padding:4px 5px">${_n(m.mdd_pct, 1)}%</td>
    </tr>`;
  }).join("");

  const allRows = (d.items || []).map((it) => {
    const st = (it.field && it.field.state) || "SUPERPOSED_WAIT";
    const col = st === "COLLAPSED_BULL" ? "#22c98a" : st === "COLLAPSED_BEAR" ? "#f0385a" : "#94a3b8";
    const active = it.asset === f.asset ? "background:rgba(56,189,248,0.08);" : "";
    return `<tr data-qf-sym="${_e(it.asset)}" style="${active}border-top:1px solid #1e293b;cursor:pointer">
      <td style="padding:4px 5px"><b>${_e(it.asset)}</b></td>
      <td style="padding:4px 5px;color:${col};font-weight:700;font-size:10px">${_e(st.replace(/_/g, " "))}</td>
      <td style="padding:4px 5px">${_n((it.field || {}).interference, 2)}</td>
      <td style="padding:4px 5px">${_n((it.field || {}).entropy, 2)}</td>
      <td style="padding:4px 5px;font-size:10px">${_e((it.emotion || {}).label || "—")}</td>
      <td style="padding:4px 5px;font-size:10px">${(it.hedge || {}).carry_7d_ann_pct != null ? `${_n(it.hedge.carry_7d_ann_pct, 1)}%` : "—"}</td>
    </tr>`;
  }).join("");

  const ladHtml = f.ladder
    ? `<div style="margin-top:6px;padding:6px 8px;background:#0f172a;border:1px solid #1e293b;border-radius:6px;font-size:10.5px">
         <b>Collapsed Trigger Ladder:</b> SL ${_p(f.ladder.sl)} (${_n(f.ladder.sl_bps, 0)} bp) · 1R ${_p(f.ladder.tp_1to1)} · 2R ${_p(f.ladder.tp_2to1)}
       </div>`
    : "";

  host.innerHTML = `<div class="panel">
      <div class="panel-h">Ψ MARKET FIELD — ${f.asset} <span class="dim">${d.collapsed_count}/${d.total_assets} collapsed · lean Emotion + Hedge + Superposition</span></div>
      <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:6px 0 8px">
        ${svg}
        <div style="flex:1;min-width:190px">
          <div style="font-size:14px;font-weight:800;color:${stCol}">${_e(fl.state.replace(/_/g, " "))}</div>
          <div style="font-size:10.5px;color:#cbd5e1;margin:2px 0">Interference <b style="color:${intCol}">${Number(fl.interference) >= 0 ? "+" : ""}${_n(fl.interference, 2)} (${_e(fl.interference_label)})</b> · Entropy <b>${_n(fl.entropy, 2)}</b></div>
          <div class="dim" style="font-size:10px;line-height:1.35">${_e(fl.reason || "")}</div>
        </div>
      </div>
      ${_bar("|BULL⟩ Trend+Flow+Liquidity", fl.p_bull, amp.alpha_bull, "#22c98a")}
      ${_bar("|BEAR⟩ Downside+Flow+Drain", fl.p_bear, amp.beta_bear, "#f0385a")}
      ${_bar("|CHOP⟩ Entangled / Superposed", fl.p_chop, amp.gamma_chop, "#f59e0b")}
      ${ladHtml}
    </div>
    <div class="panel">
      <div class="panel-h">CROWD EMOTION + MARKET HEDGE SIGNALS <span class="dim">real data only · zero fake weights</span></div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:6px">
        ${_card("Crowd State", em.label || "—", `OF24 Z ${_n(em.of_24_z, 2)} · Fund Z ${_n(em.funding_z, 2)}`, em.label && em.label.includes("EUPHORIA") ? "#f59e0b" : em.label === "CAPITULATION" ? "#f0385a" : "#38bdf8")}
        ${_card("Panic Pulse", _n(em.panic_pulse, 2), `Vol ${_n(em.vol_ratio, 2)}× · DD7d ${_n(em.dd_7d_pct, 1)}%`, Number(em.panic_pulse) >= 0.65 ? "#f0385a" : "#e2e8f0")}
        ${_card("Hedge / Basis", hg.label || "—", `Basis ${hg.basis_bps != null ? _n(hg.basis_bps, 1) + " bp" : "spot n/a"} · Carry ${hg.carry_7d_ann_pct != null ? _n(hg.carry_7d_ann_pct, 1) + "%" : "—"}`, "#22c98a")}
        ${_card("Liquidity & Macro", `${mac.liquidity_regime || "?"} / ${mac.macro_regime || "?"}`, `SC Δ30d ${mac.stablecoin_d30d != null ? _n(mac.stablecoin_d30d, 1) + "%" : "—"} · DXY ${mac.dxy_d30d != null ? _n(mac.dxy_d30d, 1) + "%" : "—"} · VIX ${_n(mac.vix, 1)}`, "#e2e8f0")}
      </div>
      <div class="dim" style="font-size:9.5px;margin-top:6px">Display context: Fear &amp; Greed <b>${mac.fng_display_only != null ? _n(mac.fng_display_only, 0) : "—"}/100</b> (0.0 vote weight) · BTC.D <b>${mac.btc_dominance_pct != null ? _n(mac.btc_dominance_pct, 1) + "%" : "—"}</b> · DeFi TVL Δ30d <b>${mac.tvl_d30d != null ? _n(mac.tvl_d30d, 1) + "%" : "—"}</b> · US10Y <b>${mac.us10y != null ? _n(mac.us10y, 2) + "%" : "—"}</b> · HY OAS <b>${mac.hy_spread != null ? _n(mac.hy_spread, 2) + "%" : "—"}</b></div>
    </div>
    <div class="panel">
      <div class="panel-h">9-ASSET SUPERPOSITION MATRIX <span class="dim">tap a row to focus</span></div>
      <div style="overflow-x:auto"><table style="width:100%;border-collapse:collapse;font-size:10.5px;min-width:420px">
        <thead><tr style="color:#64748b;text-align:left"><th style="padding:3px 5px">Asset</th><th style="padding:3px 5px">Field State</th><th style="padding:3px 5px">I</th><th style="padding:3px 5px">S</th><th style="padding:3px 5px">Emotion</th><th style="padding:3px 5px">Carry</th></tr></thead>
        <tbody>${allRows}</tbody>
      </table></div>
    </div>
    <div class="panel">
      <div class="panel-h">6Y CAUSAL BACKTEST (2021–2026) <span class="dim">n_trials=${v6.n_trials_total || "—"} · ${_e(v6.status_badge || "RESEARCH")}</span></div>
      ${v6Rows ? `<div style="overflow-x:auto"><table style="width:100%;border-collapse:collapse;font-size:10px;min-width:440px">
        <thead><tr style="color:#64748b;text-align:left"><th style="padding:3px 5px">Variant</th><th style="padding:3px 5px">WR (n)</th><th style="padding:3px 5px">PF</th><th style="padding:3px 5px">6Y Net</th><th style="padding:3px 5px">OOS 25–26</th><th style="padding:3px 5px">MDD</th></tr></thead>
        <tbody>${v6Rows}</tbody>
      </table></div>` : `<div class="dim pad">Run scripts/research_quantum_field_6y.py to populate honest 6Y stats.</div>`}
    </div>`;

  host.querySelectorAll("[data-qf-sym]").forEach((tr) => {
    tr.addEventListener("click", () => {
      const sym = tr.getAttribute("data-qf-sym");
      if (sym) loadQuantumFieldView(sym);
    });
  });
}
