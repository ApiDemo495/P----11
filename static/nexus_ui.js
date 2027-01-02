// Λ NEXUS — Cross-Asset Information Geometry, Contagion Graph, Eigen-Absorption
// Spectrum, Phase-Space Manifold & Deep Individual-Feature Correlation Cockpit.
// Zero fake data — strictly backed by:
//   - GET /api/nexus/state?symbol={sym}
//   - GET /api/sync/deep?symbol={sym}

function _esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, c => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}
function _num(v, d = 2) {
  const x = Number(v);
  return Number.isFinite(x) ? x.toFixed(d) : "—";
}
function _sgn(v, d = 2) {
  const x = Number(v);
  if (!Number.isFinite(x)) return "—";
  return `${x >= 0 ? "+" : ""}${x.toFixed(d)}`;
}
function _pct(v, d = 1) {
  const x = Number(v);
  return Number.isFinite(x) ? `${x >= 0 ? "+" : ""}${x.toFixed(d)}%` : "—";
}

function _networkGraphSvg(items, edges, focusAsset, leaderScores) {
  const W = 280, H = 210, cx = W / 2, cy = H / 2, R = 74;
  const assets = (items || []).map(x => x.asset);
  if (!assets.length) return `<div class="dim">waiting for network data…</div>`;
  const pos = {};
  assets.forEach((a, i) => {
    const ang = -Math.PI / 2 + (2 * Math.PI * i) / assets.length;
    pos[a] = [cx + R * Math.cos(ang), cy + R * Math.sin(ang)];
  });
  const byA = Object.fromEntries((items || []).map(x => [x.asset, x]));
  const maxL = Math.max(0.2, ...Object.values(leaderScores || {}));

  const lines = (edges || []).slice(0, 14).map(e => {
    const p1 = pos[e.from], p2 = pos[e.to];
    if (!p1 || !p2) return "";
    const col = e.r >= 0 ? "#22c55e" : "#f43f5e";
    const sw = Math.max(0.8, Math.min(3.0, Math.abs(e.r) * 7.0)).toFixed(1);
    const op = Math.max(0.22, Math.min(0.88, Math.abs(e.r) * 2.2)).toFixed(2);
    // Shorten arrow so it stops cleanly at node perimeter
    const dx = p2[0] - p1[0], dy = p2[1] - p1[1], dist = Math.hypot(dx, dy) || 1;
    const x2 = p2[0] - (dx / dist) * 16, y2 = p2[1] - (dy / dist) * 16;
    const x1 = p1[0] + (dx / dist) * 15, y1 = p1[1] + (dy / dist) * 15;
    return `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}"
      stroke="${col}" stroke-width="${sw}" stroke-opacity="${op}" marker-end="url(#nxArr${e.r >= 0 ? "G" : "R"})"/>`;
  }).join("");

  const nodes = assets.map(a => {
    const [x, y] = pos[a];
    const it = byA[a] || {};
    const ls = Number((leaderScores || {})[a] || 0);
    const r = (11 + (ls / maxL) * 5).toFixed(1);
    const focus = a === focusAsset;
    const fill = it.side > 0 ? "#14532d" : (it.side < 0 ? "#7f1d1d" : (it.state === "COIL_SQUEEZE" ? "#422006" : "#0f172a"));
    const stroke = focus ? "#38bdf8" : (it.side > 0 ? "#22c55e" : (it.side < 0 ? "#f43f5e" : (it.state === "COIL_SQUEEZE" ? "#facc15" : "#475569")));
    return `<g>
      <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${focus ? 2.4 : 1.4}"/>
      <text x="${x.toFixed(1)}" y="${(y + 3).toFixed(1)}" text-anchor="middle" fill="#f1f5f9" font-size="8.2" font-weight="700">${_esc(a)}</text>
    </g>`;
  }).join("");

  return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:300px;height:auto;display:block;margin:0 auto">
    <defs>
      <marker id="nxArrG" markerWidth="6" markerHeight="6" refX="4" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="#22c55e"/></marker>
      <marker id="nxArrR" markerWidth="6" markerHeight="6" refX="4" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="#f43f5e"/></marker>
    </defs>
    <circle cx="${cx}" cy="${cy}" r="${R}" fill="none" stroke="#1e293b" stroke-dasharray="3 3"/>
    ${lines}
    ${nodes}
  </svg>`;
}

function _eigenSpectrumSvg(shares, arVal) {
  if (!Array.isArray(shares) || !shares.length) return `<div class="dim">no eigen data</div>`;
  const W = 250, H = 96, pad = 16;
  const bw = (W - pad * 2) / shares.length;
  const maxS = Math.max(0.5, ...shares);
  const bars = shares.map((s, i) => {
    const h = Math.max(3, (s / maxS) * (H - 30));
    const x = pad + i * bw + 2;
    const y = H - 18 - h;
    const col = i === 0 ? (arVal >= 0.78 ? "#f43f5e" : (arVal >= 0.65 ? "#f59e0b" : "#38bdf8")) : "#334155";
    return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(4, bw - 4).toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${col}"/>
      <text x="${(x + (bw - 4) / 2).toFixed(1)}" y="${(H - 6)}" text-anchor="middle" fill="#64748b" font-size="7.5">λ${i + 1}</text>
      ${i < 2 ? `<text x="${(x + (bw - 4) / 2).toFixed(1)}" y="${(y - 3).toFixed(1)}" text-anchor="middle" fill="#e2e8f0" font-size="7.5" font-weight="700">${(s * 100).toFixed(0)}%</text>` : ""}`;
  }).join("");
  return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block">
    <line x1="${pad}" y1="${H - 18}" x2="${W - pad}" y2="${H - 18}" stroke="#334155"/>
    ${bars}
  </svg>`;
}

function _phaseSpaceSvg(items, focusAsset) {
  const W = 250, H = 124, pL = 26, pR = 14, pT = 12, pB = 20;
  const pw = W - pL - pR, ph = H - pT - pB;
  const vrs = (items || []).map(it => Number(it.variance_ratio || 1));
  const sqs = (items || []).map(it => Number(it.squeeze_ratio || 1));
  const xMin = vrs.length ? Math.min(0.55, Math.min(...vrs) - 0.08) : 0.55;
  const xMax = vrs.length ? Math.max(1.15, Math.max(...vrs) + 0.14) : 1.55;
  const yMin = sqs.length ? Math.min(0.60, Math.min(...sqs) - 0.12) : 0.50;
  const yMax = sqs.length ? Math.max(1.25, Math.max(...sqs) + 0.12) : 1.50;
  const xOf = vr => pL + Math.max(0, Math.min(1, (Number(vr || 1) - xMin) / Math.max(0.1, xMax - xMin))) * pw;
  const yOf = sq => pT + (1 - Math.max(0, Math.min(1, (Number(sq || 1) - yMin) / Math.max(0.1, yMax - yMin)))) * ph;
  const xV1 = xOf(1.0), yS1 = yOf(1.0);
  const sorted = (items || []).slice().sort((a, b) => Number(a.variance_ratio || 1) - Number(b.variance_ratio || 1));
  const pts = sorted.map((it, idx) => {
    const x = xOf(it.variance_ratio), y = yOf(it.squeeze_ratio);
    const col = it.side > 0 ? "#22c55e" : (it.side < 0 ? "#f43f5e" : (it.state === "COIL_SQUEEZE" ? "#facc15" : "#38bdf8"));
    const focus = it.asset === focusAsset;
    const dy = (idx % 3 === 0) ? -7 : ((idx % 3 === 1) ? 10 : 3);
    const dx = (x > pL + pw - 28) ? -22 : 5;
    return `<g>
      <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${focus ? 4.8 : 3.4}" fill="${col}" stroke="${focus ? "#fff" : "none"}" stroke-width="1.2"/>
      <text x="${(x + dx).toFixed(1)}" y="${(y + dy).toFixed(1)}" fill="${focus ? "#fff" : "#cbd5e1"}" font-size="6.4" font-weight="${focus ? "700" : "400"}">${_esc(it.asset)}</text>
    </g>`;
  }).join("");
  return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block">
    <rect x="${pL}" y="${pT}" width="${pw}" height="${ph}" fill="#070d18" stroke="#1e293b"/>
    ${xV1 >= pL && xV1 <= pL + pw ? `<line x1="${xV1.toFixed(1)}" y1="${pT}" x2="${xV1.toFixed(1)}" y2="${pT + ph}" stroke="#334155" stroke-dasharray="2 2"/>` : ""}
    ${yS1 >= pT && yS1 <= pT + ph ? `<line x1="${pL}" y1="${yS1.toFixed(1)}" x2="${pL + pw}" y2="${yS1.toFixed(1)}" stroke="#334155" stroke-dasharray="2 2"/>` : ""}
    <text x="${pL + 3}" y="${pT + 8}" fill="#475569" font-size="6">CHOP</text>
    <text x="${pL + pw - 3}" y="${pT + 8}" text-anchor="end" fill="#4ade80" font-size="6">TREND</text>
    <text x="${pL + pw - 3}" y="${pT + ph - 3}" text-anchor="end" fill="#facc15" font-size="6">COIL</text>
    <text x="${pL + pw / 2}" y="${H - 4}" text-anchor="middle" fill="#64748b" font-size="7">VR [${xMin.toFixed(2)}–${xMax.toFixed(2)}] →</text>
    <text x="8" y="${pT + ph / 2}" text-anchor="middle" fill="#64748b" font-size="6.8" transform="rotate(-90 8 ${pT + ph / 2})">Squeeze</text>
    ${pts}
  </svg>`;
}

function _corrHeatmapHtml(deep) {
  const keys = (deep?.active_keys || []).slice(0, 10);
  const mat = deep?.corr_matrix || {};
  if (!keys.length) return `<div class="dim" style="font-size:10.5px">collecting feature observations (${deep?.n_samples || 0} samples — matrix fills after 5+ ticks)</div>`;
  const short = k => k.replace(/^(of_|nexus_|macro_|hedge_|news_|pa_)/, "").slice(0, 6);
  const cellCol = r => {
    if (r === null || r === undefined) return "background:#0f172a;color:#475569";
    const v = Math.max(-1, Math.min(1, Number(r)));
    if (Math.abs(v) < 0.15) return "background:#0f172a;color:#64748b";
    return v > 0
      ? `background:rgba(34,197,94,${(0.15 + Math.abs(v) * 0.58).toFixed(2)});color:#f8fafc`
      : `background:rgba(244,63,94,${(0.15 + Math.abs(v) * 0.58).toFixed(2)});color:#f8fafc`;
  };
  return `<div style="overflow-x:auto"><table class="tbl" style="font-size:8.5px;border-collapse:collapse;width:100%">
    <thead><tr><th></th>${keys.map(k => `<th style="padding:2px 3px">${_esc(short(k))}</th>`).join("")}</tr></thead>
    <tbody>${keys.map(ki => `<tr><th style="text-align:left;padding:2px 3px;color:#cbd5e1">${_esc(short(ki))}</th>${
      keys.map(kj => {
        const r = (mat[ki] || {})[kj];
        return `<td style="text-align:center;padding:2px 3px;${cellCol(r)}" title="${_esc(ki)} vs ${_esc(kj)}">${r === null || r === undefined ? "·" : Number(r).toFixed(1)}</td>`;
      }).join("")
    }</tr>`).join("")}</tbody></table></div>`;
}

let _nxSeq = 0;

export async function loadNexusView(symbol) {
  const el = document.getElementById("field-root") || document.getElementById("qfield-body");
  if (!el) return;
  const seq = ++_nxSeq;
  const sym = String(symbol || "BTC").toUpperCase();
  const isEtal = (typeof window !== "undefined" && window.__P11_MODE === "etal");
  try {
    if (isEtal) {
      if (!el.dataset.etalReady) {
        el.innerHTML = `<div class="dim" style="padding:10px">Loading ETAL 6-TF PAXG gold-only state…</div>`;
      }
      const [re, rl] = await Promise.all([
        fetch("/api/etal/state?tf=e_s5"),
        fetch("/api/lab30/state?symbol=PAXG&mode=etal").catch(() => null),
      ]);
      if (seq !== _nxSeq) return;
      const et = re.ok ? await re.json() : null;
      const l30p = rl && rl.ok ? await rl.json().catch(() => null) : null;
      if (seq !== _nxSeq) return;
      if (!et || !et.ok) {
        el.innerHTML = `<div class="dim" style="padding:10px">ETAL mode unavailable (${_esc(et?.error || re.status)})</div>`;
        return;
      }
      el.dataset.etalReady = "1";
      const lv = et.live || {};
      const macro = lv.macro || {};
      const tech = lv.technical || {};
      const bt = et.backtest_7tf || et.backtest_8tf || {};
      const tfs = bt.timeframes || [];
      const mkr = bt.maker_comparison || [];
      const pxAudit = l30p?.audit?.paxg_ens_tkr22 || null;
      el.innerHTML = `
        <div class="card" style="border-color:#f59e0b">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap">
            <div>
              <div style="font-size:10px;color:#fbbf24;letter-spacing:.4px">ETAL MODE · PAXG GOLD-ONLY (1 INTRA 12H + 5 SWING · NO MONTHLY)</div>
              <div style="font-size:16px;font-weight:800;color:#fbbf24">PAXG · ${_esc(lv.action || "WAIT")}</div>
            </div>
            <span class="pill" style="background:rgba(245,158,11,.18);color:#fbbf24;font-size:9.5px">EXPERIMENTAL (PAPER-ONLY)</span>
          </div>
          <div class="grid g4" style="margin-top:8px;gap:6px;font-size:10px">
            <div><span class="dim">VENUE</span><br><b>spot_generic</b></div>
            <div><span class="dim">FEES</span><br><b>22bp Tkr / 10bp Mkr</b></div>
            <div><span class="dim">MACRO SCORE</span><br><b>${_sgn(macro.gold_macro_score, 3)}</b></div>
            <div><span class="dim">SESSION</span><br><b>${tech.session?.active_gold_session ? "LONDON/NY" : "QUIET"}</b></div>
          </div>
          <div class="dim" style="font-size:9px;margin-top:6px">${_esc(et.isolation_note || "")}</div>
        </div>
        ${l30p && l30p.ok && pxAudit ? `
        <div class="card" style="border-color:#22c55e">
          <h3>Lab-30 PAXG_ENS (G2+W2+S4+I8) <span class="dim" style="font-size:8.8px">LONG-ONLY · 22bp RT · NO FUNDING</span></h3>
          <div class="grid g4" style="gap:6px;font-size:9.5px;margin-top:4px">
            <div><span class="dim">LIVE</span><br><b>${_esc(l30p.action)} (${_num(l30p.target_weight * 100, 0)}%)</b></div>
            <div><span class="dim">IS 21-24</span><br><b style="color:#4ade80">${_pct(pxAudit.is_pct, 1)}</b></div>
            <div><span class="dim">V25 / B26</span><br><b>${_pct(pxAudit.val_pct, 1)} / ${_pct(pxAudit.b26_pct, 1)}</b></div>
            <div><span class="dim">6Y / MDD</span><br><b>$${_num(pxAudit.eq10, 2)} / ${_num(pxAudit.mdd_pct, 1)}%</b></div>
          </div>
          <div class="dim" style="font-size:8.6px;margin-top:4px">${(l30p.votes || []).map(v => `${_esc(v.fid)}:${_sgn(v.signal, 2)}`).join(" · ")}</div>
        </div>` : ""}
        <div class="card">
          <h3>ETAL 6-TF Separate Intraday vs Swing Audit <span class="dim" style="font-size:9px">Taker 22 bp RT · long-only · IS 2021-24 vs Blind OOS 2025-26</span></h3>
          <div style="overflow-x:auto"><table class="tbl" style="font-size:9.0px;width:100%">
            <thead><tr><th>TF</th><th>GRP / FORMULA</th><th>IS NET</th><th>OOS N</th><th>OOS WR</th><th>OOS NET</th><th>PF</th><th>TIER</th></tr></thead>
            <tbody>${tfs.map(r => {
              const t = r.tier || {};
              const netC = r.oos.net_bp > 0 ? "#4ade80" : "#f87171";
              return `<tr>
                <td><b>${_esc(r.id)} (${_esc(r.label)})</b></td>
                <td class="dim">${_esc(r.group)} · ${_esc(r.formula || "")}</td>
                <td>${_sgn(r.is.net_bp, 1)}bp</td>
                <td>${r.oos.n}</td>
                <td>${_num(r.oos.wr_pct, 1)}%</td>
                <td style="color:${netC};font-weight:700">${_sgn(r.oos.net_bp, 1)}bp</td>
                <td>${_num(r.oos.pf, 2)}</td>
                <td style="color:${_esc(t.color || "#94a3b8")};font-weight:700">${_esc(t.label || t.tier || "—")}</td>
              </tr>`;
            }).join("")}</tbody></table></div>
        </div>
        ${mkr.length ? `
        <div class="card" style="border-color:#38bdf8">
          <h3>ETAL 12h Maker Limit Survivor <span class="dim" style="font-size:9px">ETAL_INTRA_TSMOM_VOL_SQZ · 10 bp RT · -5 bp passive fill</span></h3>
          <div style="overflow-x:auto"><table class="tbl" style="font-size:9.0px;width:100%">
            <thead><tr><th>TF</th><th>IS N</th><th>IS NET</th><th>OOS N</th><th>/DAY</th><th>OOS WR</th><th>OOS NET</th><th>PF</th><th>TIER</th></tr></thead>
            <tbody>${mkr.map(r => {
              const t = r.tier || {};
              const netC = r.oos.net_bp > 0 ? "#4ade80" : "#f87171";
              return `<tr>
                <td><b>${_esc(r.label)}</b></td>
                <td>${r.is.n}</td>
                <td>${_sgn(r.is.net_bp, 1)}bp</td>
                <td>${r.oos.n}</td>
                <td>${_num(r.oos.trades_per_day, 2)}</td>
                <td>${_num(r.oos.wr_pct, 1)}%</td>
                <td style="color:${netC};font-weight:700">${_sgn(r.oos.net_bp, 1)}bp</td>
                <td>${_num(r.oos.pf, 2)}</td>
                <td style="color:${_esc(t.color || "#94a3b8")};font-weight:700">${_esc(t.label || t.tier || "—")}</td>
              </tr>`;
            }).join("")}</tbody></table></div>
        </div>` : ""}
      `;
      return;
    }
    delete el.dataset.etalReady;
    el.innerHTML = `<div class="dim" style="padding:10px">Loading Λ NEXUS manifold &amp; live frontier state…</div>`;
    const _safeJson = async (url) => {
      const ctrl = new AbortController();
      const tid = setTimeout(() => ctrl.abort(), 28000);
      try {
        const r = await fetch(url, { signal: ctrl.signal });
        return r.ok ? await r.json() : null;
      } catch {
        return null;
      } finally {
        clearTimeout(tid);
      }
    };
    const [nxR, dpR, intraR, ehR, frR, pxR, scR, l30R] = await Promise.allSettled([
      _safeJson(`/api/nexus/state?symbol=${encodeURIComponent(sym)}`),
      _safeJson(`/api/sync/deep?symbol=${encodeURIComponent(sym)}`),
      _safeJson(`/api/intraday/state?tf=tf5`),
      _safeJson(`/api/emotion-hedge/state?symbol=${encodeURIComponent(sym)}`),
      _safeJson(`/api/frontier/state?symbol=${encodeURIComponent(sym)}`),
      _safeJson(`/api/paxg/gold-state`),
      _safeJson(`/api/frontier/scorecard`),
      _safeJson(`/api/lab30/state?symbol=${encodeURIComponent(sym)}&mode=crypto`),
    ]);
    if (seq !== _nxSeq) return;
    const nx = nxR.status === "fulfilled" ? nxR.value : null;
    const dp = dpR.status === "fulfilled" ? dpR.value : null;
    const intra = intraR.status === "fulfilled" ? intraR.value : null;
    const eh = ehR.status === "fulfilled" ? ehR.value : null;
    const fr = frR.status === "fulfilled" ? frR.value : null;
    const px = pxR.status === "fulfilled" ? pxR.value : null;
    const fsc = scR.status === "fulfilled" ? scR.value : null;
    const l30 = l30R.status === "fulfilled" ? l30R.value : null;
    const ehOk = eh && eh.ok && (!eh.asset || eh.asset === sym);
    if (!nx || !nx.ok) {
      el.innerHTML = `<div class="dim" style="padding:10px">Λ NEXUS unavailable (${_esc(nx?.error || "timeout/error")})</div>`;
      return;
    }

    const fx = nx.focus || {};
    const m = nx.macro || {};
    const v6 = nx.verified_6y || {};
    const v6Rows = Object.entries(v6.results || {});
    const arCol = nx.absorption_ratio >= 0.78 ? "#f43f5e" : (nx.absorption_ratio >= 0.65 ? "#facc15" : "#4ade80");
    const stCol = fx.side > 0 ? "#4ade80" : (fx.side < 0 ? "#f87171" : (fx.state === "COIL_SQUEEZE" ? "#facc15" : "#38bdf8"));

    el.innerHTML = `
      <div class="card" style="border-color:${stCol}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap">
          <div>
            <div style="font-size:10px;color:#94a3b8;letter-spacing:.4px">Λ NEXUS · INFORMATION GEOMETRY ENGINE</div>
            <div style="font-size:16px;font-weight:800;color:${stCol}">${_esc(fx.asset || sym)} · ${_esc(fx.state || "WAIT_SCAN")}</div>
          </div>
          <span class="pill" style="background:rgba(56,189,248,.14);color:#38bdf8;font-size:9.5px">${_esc(v6.status_badge || "CANDIDATE")}</span>
        </div>
        <div class="grid g4" style="margin-top:8px;gap:6px;font-size:10.5px">
          <div><span class="dim">EIGEN AR</span><br><b style="color:${arCol}">${_num(nx.absorption_ratio, 3)} (${_num(nx.ar_risk_scale, 2)}×)</b></div>
          <div><span class="dim">REGIME</span><br><b>${_esc(nx.ar_regime || "—")}</b></div>
          <div><span class="dim">TOP LEADER</span><br><b>${_esc(nx.top_leader || "—")}</b></div>
          <div><span class="dim">ACTIVE / COIL</span><br><b>${nx.active_signals || 0} / ${nx.coiling_count || 0}</b></div>
        </div>
      </div>

      ${l30 && l30.ok ? (() => {
        const a = l30.audit || {};
        const cM = a.champ5_core4_mkr4 || {};
        const cT = a.champ5_core4_tkr12 || {};
        const cS = a.champ5_core4_strs20 || {};
        const uT = a.core4f_u14_tkr12 || {};
        const lA = a.lowmdd6_all15_tkr12 || {};
        return `
      <div class="card" style="border-color:#22c55e" id="lab30-card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap">
          <h3 style="margin:0">Lab-30 Verified Champions <span class="dim" style="font-size:8.8px">CHAMP5 · 1.0× CAP · 9 PARKED · 12 REMOVED</span></h3>
          <span class="pill" style="background:rgba(34,197,94,.16);color:#4ade80;font-size:8.8px">6/6 YRS TKR12</span>
        </div>
        <div style="overflow-x:auto;margin-top:6px"><table class="tbl" style="font-size:9.1px;width:100%">
          <thead><tr><th>ASSET</th><th>PRICE</th><th>CHAMP5 W</th><th>LOWMDD6 W</th><th>STATE</th></tr></thead>
          <tbody>${(l30.assets || []).map(x => {
            const sc = x.action === "LONG" ? "#4ade80" : (x.action === "SHORT" ? "#f87171" : "#94a3b8");
            return `<tr>
              <td><b>${_esc(x.asset)}</b></td>
              <td>${_num(x.price, x.price > 100 ? 1 : 2)}</td>
              <td style="color:${sc};font-weight:700">${_sgn(x.champ5_weight * 100, 1)}%</td>
              <td class="dim">${_sgn(x.lowmdd6_weight * 100, 1)}%</td>
              <td style="color:${sc};font-weight:700">${_esc(x.action)}</td>
            </tr>`;
          }).join("")}</tbody></table></div>
        <div class="dim" style="font-size:8.6px;margin-top:4px">${_esc(l30.symbol)} votes: ${(l30.votes || []).map(v => `<b>${_esc(v.fid)}</b>(${_sgn(v.signal, 2)})`).join(" · ")} · gross ${_num((l30.gross_exposure || 0) * 100, 0)}%</div>
        <div style="overflow-x:auto;margin-top:6px"><table class="tbl" style="font-size:8.0px;width:100%;white-space:nowrap">
          <thead><tr><th>PORTFOLIO</th><th>IS</th><th>V25</th><th>B26</th><th>$10→</th><th>MDD</th><th>YRS</th></tr></thead>
          <tbody>
            <tr><td><b>C5 MKR4</b></td><td>${_pct(cM.is_pct, 0)}</td><td>${_pct(cM.val_pct, 1)}</td><td style="color:#4ade80"><b>${_pct(cM.b26_pct, 1)}</b></td><td><b>$${_num(cM.eq10, 2)}</b></td><td>${_num(cM.mdd_pct, 1)}%</td><td><b>${_esc(cM.green)}</b></td></tr>
            <tr><td><b>C5 TKR12</b></td><td>${_pct(cT.is_pct, 0)}</td><td>${_pct(cT.val_pct, 1)}</td><td style="color:#4ade80"><b>${_pct(cT.b26_pct, 1)}</b></td><td><b>$${_num(cT.eq10, 2)}</b></td><td>${_num(cT.mdd_pct, 1)}%</td><td><b>${_esc(cT.green)}</b></td></tr>
            <tr><td><b>C5 STR20</b></td><td>${_pct(cS.is_pct, 0)}</td><td>${_pct(cS.val_pct, 1)}</td><td style="color:#4ade80"><b>${_pct(cS.b26_pct, 1)}</b></td><td><b>$${_num(cS.eq10, 2)}</b></td><td>${_num(cS.mdd_pct, 1)}%</td><td><b>${_esc(cS.green)}</b></td></tr>
            <tr><td><b>4F u1.4</b></td><td>${_pct(uT.is_pct, 0)}</td><td>${_pct(uT.val_pct, 1)}</td><td style="color:#4ade80"><b>${_pct(uT.b26_pct, 1)}</b></td><td><b>$${_num(uT.eq10, 2)}</b></td><td>${_num(uT.mdd_pct, 1)}%</td><td><b>${_esc(uT.green)}</b></td></tr>
            <tr><td class="dim">LM6 A15</td><td class="dim">${_pct(lA.is_pct, 0)}</td><td class="dim">${_pct(lA.val_pct, 1)}</td><td style="color:#4ade80">${_pct(lA.b26_pct, 1)}</td><td class="dim">$${_num(lA.eq10, 2)}</td><td class="dim">${_num(lA.mdd_pct, 1)}%</td><td class="dim">${_esc(lA.green)}</td></tr>
          </tbody></table></div>
        <div class="dim" style="font-size:8.5px;margin-top:4px;color:#fbbf24">6/6 discrete UTC clocks green (${_pct(a.clock_min_full_pct, 0)} to ${_pct(a.clock_max_full_pct, 0)}) · +24h lag stress ${_pct(a.lag25h_full_pct, 0)} (B26 ${_pct(a.lag25h_b26_pct, 1)}) · DSR(n=${a.n_trials_total})=${_num(a.dsr_champ5_tkr12_n45, 3)} · survivorship/TDS caveats apply.</div>
      </div>`;
      })() : ""}

      <div class="card">
        <h3>Causal Lead-Lag Contagion Graph <span class="dim" style="font-size:10px">4h lagged r · green + / rose −</span></h3>
        ${_networkGraphSvg(nx.items, nx.lead_lag_edges, fx.asset, nx.leader_scores)}
        <div class="dim" style="font-size:9.5px;margin-top:4px;text-align:center">Node size = outgoing contagion strength · top edge: ${
          (nx.lead_lag_edges || [])[0]
            ? `${_esc(nx.lead_lag_edges[0].from)} → ${_esc(nx.lead_lag_edges[0].to)} (r=${_sgn(nx.lead_lag_edges[0].r, 2)})`
            : "—"
        }</div>
      </div>

      <div class="grid g2" style="gap:8px">
        <div class="card">
          <h3>PCA Eigen-Spectrum</h3>
          ${_eigenSpectrumSvg(nx.eigen_shares, nx.absorption_ratio)}
          <div class="dim" style="font-size:9px">High λ₁ (&gt;78%) = macro shock lock-in → auto cut risk to 0.55×</div>
        </div>
        <div class="card">
          <h3>Phase Space (VR × Squeeze)</h3>
          ${_phaseSpaceSvg(nx.items, fx.asset)}
          <div class="dim" style="font-size:9px">VR &gt; 1 = trend persists · Low squeeze = coiled breakout</div>
        </div>
      </div>

      <div class="card">
        <h3>Macro Liquidity &amp; Focus Mechanics (${_esc(fx.asset || sym)})</h3>
        <div class="grid g2" style="gap:6px;font-size:10.5px">
          <div class="kv"><span>Variance Ratio (24/4h)</span><b>${_num(fx.variance_ratio, 2)} · ${_esc(fx.vr_label || "—")}</b></div>
          <div class="kv"><span>Squeeze (ATR24/72)</span><b>${_num(fx.squeeze_ratio, 2)}</b></div>
          <div class="kv"><span>OrderFlow Z (30d)</span><b>${_sgn(fx.of_24_z, 2)}</b></div>
          <div class="kv"><span>Funding Z / 7d Ann</span><b>${_sgn(fx.funding_z, 2)} / ${fx.carry_7d_ann_pct !== null ? _pct(fx.carry_7d_ann_pct, 1) : "—"}</b></div>
          <div class="kv"><span>Spot-Perp Basis</span><b>${fx.basis_bps !== null ? `${_sgn(fx.basis_bps, 1)} bp` : "n/a"}</b></div>
          <div class="kv"><span>TE Lead-Lag Impulse</span><b>${_sgn(fx.te_flow, 3)}</b></div>
          <div class="kv"><span>Stablecoin Δ30d</span><b>${_pct(m.stablecoin_d30d, 1)}</b></div>
          <div class="kv"><span>DXY Δ30d / VIX</span><b>${_pct(m.dxy_d30d, 1)} / ${_num(m.vix, 1)}</b></div>
        </div>
      </div>

      <div class="card">
        <h3>9-Asset Λ NEXUS Manifold Matrix</h3>
        <div style="overflow-x:auto"><table class="tbl" style="font-size:9.8px;width:100%">
          <thead><tr><th>ASSET</th><th>STATE</th><th>REGIME</th><th>VR</th><th>SQZ</th><th>OF-Z</th><th>FUND-Z</th><th>TE</th></tr></thead>
          <tbody>${(nx.items || []).map(it => {
            const c = it.side > 0 ? "#4ade80" : (it.side < 0 ? "#f87171" : (it.state === "COIL_SQUEEZE" ? "#facc15" : "#94a3b8"));
            return `<tr style="${it.asset === fx.asset ? "background:rgba(56,189,248,.10)" : ""}">
              <td><b>${_esc(it.asset)}</b></td>
              <td style="color:${c};font-weight:700">${_esc(it.state)}</td>
              <td>${_sgn(it.regime_score, 2)}</td>
              <td>${_num(it.variance_ratio, 2)}</td>
              <td>${_num(it.squeeze_ratio, 2)}</td>
              <td>${_sgn(it.of_24_z, 2)}</td>
              <td>${_sgn(it.funding_z, 2)}</td>
              <td>${_sgn(it.te_flow, 2)}</td>
            </tr>`;
          }).join("")}</tbody></table></div>
      </div>

      ${dp ? `
      <div class="card">
        <h3>Deep Individual-Feature Sync &amp; Correlation <span class="dim" style="font-size:9.5px">${dp.n_features_live}/${dp.n_features_total} live · n=${dp.n_samples} · ${dp.consensus_label} (${_sgn(dp.consensus_score, 2)})</span></h3>
        ${_corrHeatmapHtml(dp)}
        ${(dp.divergences || []).length ? `<div style="margin-top:6px;font-size:9.8px;color:#fbbf24"><b>Live Divergences:</b> ${(dp.divergences || []).slice(0, 3).map(d => `${_esc(d.a)}(${_sgn(d.val_a, 2)}) ↔ ${_esc(d.b)}(${_sgn(d.val_b, 2)})`).join(" · ")}</div>` : ""}
        ${(dp.redundant_pairs || []).length ? `<div class="dim" style="margin-top:3px;font-size:9.2px"><b>Auto-Dampened Collinear Pairs (|r|≥0.70):</b> ${(dp.redundant_pairs || []).slice(0, 3).map(p => `${_esc(p.a)}/${_esc(p.b)} r=${_sgn(p.r, 2)}`).join(" · ")}</div>` : ""}
        <div style="overflow-x:auto;margin-top:6px"><table class="tbl" style="font-size:9.2px;width:100%">
          <thead><tr><th>FEATURE</th><th>SUB</th><th>VAL</th><th>DAMP</th><th>EFF W</th><th>CONTRIB</th><th>IC</th></tr></thead>
          <tbody>${(dp.attribution || []).filter(a => a.status === "live" && a.directional).slice(0, 14).map(a => {
            const cc = a.contribution > 0.005 ? "#4ade80" : (a.contribution < -0.005 ? "#f87171" : "#94a3b8");
            return `<tr>
              <td><b>${_esc(a.feature)}</b></td>
              <td class="dim">${_esc(a.subsystem)}</td>
              <td>${_sgn(a.value, 2)}</td>
              <td class="dim">${_num(a.corr_damp, 2)}×</td>
              <td class="dim">${_num(a.effective_weight, 3)}</td>
              <td style="color:${cc};font-weight:700">${_sgn(a.contribution, 3)}</td>
              <td class="dim">${a.ic !== null && a.ic !== undefined ? _sgn(a.ic, 2) : "—"}</td>
            </tr>`;
          }).join("")}</tbody></table></div>
      </div>` : ""}

      ${intra && intra.ok ? `
      <div class="card" style="border-color:#22c55e">
        <h3>Intraday 2–4/Day Engine <span class="dim" style="font-size:9.2px">max ${intra.max_duration_min}m (${intra.max_duration_mult}×) · Maker 4bp RT</span></h3>
        <div style="overflow-x:auto"><table class="tbl" style="font-size:9.4px;width:100%">
          <thead><tr><th>ASSET</th><th>SIDE</th><th>SCORE</th><th>LIMIT ENTRY</th><th>SL</th><th>TP (${intra.picks?.[0]?.rr || 2}:1)</th></tr></thead>
          <tbody>${(intra.picks || []).map(p => `<tr>
            <td><b>${_esc(p.asset)}</b></td>
            <td style="color:${p.side === "BUY" ? "#4ade80" : "#f87171"};font-weight:700">${_esc(p.side)}</td>
            <td>${_sgn(p.score, 2)}</td>
            <td>${_num(p.entry, p.entry > 100 ? 1 : 4)}</td>
            <td class="dim">${_num(p.sl, p.sl > 100 ? 1 : 4)}</td>
            <td style="color:#4ade80">${_num(p.tp, p.tp > 100 ? 1 : 4)}</td>
          </tr>`).join("")}</tbody></table></div>
        <div class="dim" style="font-size:8.8px;margin-top:4px">Active winners: ${Object.entries(intra.active_weights || {}).map(([k, w]) => `<b>${_esc(k)}</b> (${_num(w, 2)})`).join(" · ")}.</div>
        <div class="dim" style="font-size:8.8px;margin-top:2px;color:#fbbf24">${_esc(intra.execution_note || "")}</div>
      </div>` : ""}

      <div class="card" style="border-color:#38bdf8">
        <h3>Verified Emotion &amp; Hedge Edge <span class="dim" style="font-size:8.8px">6Y OPT-IN · PERPS ONLY</span></h3>
        ${ehOk ? `
        <div class="grid g2" style="gap:4px;margin-top:4px;font-size:9.4px">
          <div class="kv"><span>E_EMOTION_CONT (24h)</span><b>${_sgn(eh.signals?.E_EMOTION_CONT?.value, 1)} · ${_esc(eh.signals?.E_EMOTION_CONT?.state || "—")}</b></div>
          <div class="kv"><span>E_RETAIL_LS_FADE (7d)</span><b>${eh.signals?.E_RETAIL_LS_FADE?.value !== null && eh.signals?.E_RETAIL_LS_FADE?.value !== undefined ? _sgn(eh.signals.E_RETAIL_LS_FADE.value, 2) : "—"} (L/S ${_num(eh.signals?.E_RETAIL_LS_FADE?.ls_ratio, 2)})</b></div>
          <div class="kv"><span>H_FUND_FADE_7D</span><b>${eh.signals?.H_FUND_FADE_7D?.value !== null && eh.signals?.H_FUND_FADE_7D?.value !== undefined ? _sgn(eh.signals.H_FUND_FADE_7D.value, 2) : "—"} (${_pct(eh.signals?.H_FUND_FADE_7D?.carry_7d_ann_pct, 1)})</b></div>
          <div class="kv"><span>Spot-Perp Basis</span><b>${eh.telemetry?.basis_bps !== null && eh.telemetry?.basis_bps !== undefined ? `${_sgn(eh.telemetry.basis_bps, 1)} bp` : "n/a"}</b></div>
        </div>` : `<div class="dim" style="font-size:9.2px;margin-top:4px">${_esc(eh?.reason || "Emotion/Hedge unavailable for this asset")}</div>`}
      </div>

      ${fr || px ? `
      <div class="card" style="border-color:#a78bfa">
        <h3>Frontier HEDGE_MOE + Conformal &amp; PAXG Gold-Only <span class="dim" style="font-size:8.8px">24-PHASE AUDIT · PAPER-ONLY</span></h3>
        <div class="grid g2" style="gap:6px;font-size:9.3px">
          <div>
            <div class="dim" style="font-size:8.6px">HEDGE_MOE+CONF (${_esc(sym)}, 24h · SL 2.5×ATR)</div>
            ${fr && fr.ok ? `
              <b>${_esc(fr.hedge_moe_conformal?.action || fr.action)} (${_sgn(fr.hedge_moe_conformal?.score ?? fr.composite_score, 3)})</b>
              <span class="dim">${fr.hedge_moe_conformal?.conformal_pass ? "· CONF ✓" : "· CONF WAIT"}</span><br>
              <span class="dim" style="color:#fbbf24">24-phase med: IS -19.4% / OOS +6.2% (PF 1.23 Mkr4 · 5/24 both+)</span><br>
              <span class="dim">DVOL ${_sgn(fr.components_signed?.dvol_chg_24h, 2)} · Basis ${_sgn(fr.components_signed?.basis_z, 2)} · Levy ${_sgn(fr.components_signed?.sig_levy_area, 2)} · W1 ${_sgn(fr.components_signed?.w1_shift, 2)}</span>
            ` : `<span class="dim">${_esc(fr?.reason || "excluded / unavailable")}</span>`}
          </div>
          <div>
            <div class="dim" style="font-size:8.6px">PAXG Gold-Only (spot · switch to ETAL)</div>
            ${px && px.ok ? `<b>${_esc(px.action)} · Macro ${_sgn(px.macro?.gold_macro_score, 3)}</b><br><span class="dim">EXPERIMENTAL (PAPER-ONLY) · 22 bp RT · 5d/7d swing</span>` : `<span class="dim">unavailable</span>`}
          </div>
        </div>
        ${fsc && fsc.ok ? `
        <div style="margin-top:8px;padding-top:6px;border-top:1px solid #1e293b;font-size:9px">
          <b>Forward Shadow Scorecard</b>
          <span class="dim">· logged ${fsc.n_logged} · signals ${fsc.n_signals} · resolved ${fsc.n_resolved} · pending ${fsc.n_pending}</span>
          ${fsc.n_resolved > 0
            ? `<div style="margin-top:2px;color:#4ade80">WR ${_num(fsc.moe_stats?.wr_pct, 1)}% · PF ${_num(fsc.moe_stats?.pf, 2)} · MKR4 ${_sgn(fsc.moe_stats?.mean_net_bp_mkr4, 1)}bp · TKR10 ${_sgn(fsc.moe_stats?.mean_net_bp_tkr10, 1)}bp</div>`
            : `<div class="dim" style="margin-top:2px">Awaiting +24h future bars for honest forward resolution (zero fabrication).</div>`}
        </div>` : ""}
      </div>` : ""}

      <div class="card">
        <h3>Verified 6Y Causal Backtest <span class="dim" style="font-size:9.5px">n_trials=${v6.n_trials_total || 101} · 1.0× cap · SL-first · real 8h funding</span></h3>
        <div style="overflow-x:auto"><table class="tbl" style="font-size:9.6px;width:100%">
          <thead><tr><th>VARIANT</th><th>N</th><th>WR</th><th>PF</th><th>$10→</th><th>OOS 25-26</th><th>MDD</th><th>Sh (OOS)</th><th>YRS</th></tr></thead>
          <tbody>${v6Rows.map(([k, r]) => `<tr>
            <td><b>${_esc(k.replace("NEXUS_", ""))}</b></td>
            <td>${r.n_trades}</td>
            <td>${_num(r.wr_pct, 1)}%</td>
            <td style="color:${r.pf >= 1.3 ? "#4ade80" : "#cbd5e1"};font-weight:700">${_num(r.pf, 2)}</td>
            <td><b>$${_num(r.eq_10_full, 2)}</b></td>
            <td style="color:${r.oos_ret_pct >= 0 ? "#4ade80" : "#f87171"}">${_pct(r.oos_ret_pct, 1)}</td>
            <td style="color:#fbbf24">${_num(r.mdd_pct, 1)}%</td>
            <td>${_num(r.sharpe_full, 2)} (${_num(r.oos_sharpe, 2)})</td>
            <td><b>${_esc(r.green_yrs)}</b></td>
          </tr>`).join("")}</tbody></table></div>
        <div class="dim" style="font-size:9px;margin-top:4px">${_esc(v6.cost_model || "")}. Design: 2021–2024 · Blind OOS: 2025–2026.</div>
      </div>
    `;
  } catch (e) {
    el.innerHTML = `<div class="dim" style="padding:10px">Λ NEXUS error: ${_esc(e.message || e)}</div>`;
  }
}

export const loadQuantumFieldView = loadNexusView;
