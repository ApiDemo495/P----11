// Bookmap-style Order Flow Heatmap, Sierra-style Footprint Ladder, CVD Subchart,
// Circular Gauges, Malaysian SNR panel, and Forex Factory Macro Calendar UI.
// Zero fake data — renders strictly from live backend endpoints:
//   - GET /api/orderflow/{symbol}
//   - GET /api/news/macro-calendar
//   - malaysian_snr inside GET /api/price-action/{symbol}

function _esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, c => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

function _fmtP(v, d = 2) {
  const x = Number(v);
  if (!Number.isFinite(x)) return "—";
  if (Math.abs(x) >= 1000) return x.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  if (Math.abs(x) >= 1) return x.toFixed(Math.max(2, d));
  return x.toFixed(4);
}

function _heatColor(t) {
  // Bookmap colormap: 0 -> deep navy, 0.25 -> blue/cyan, 0.55 -> yellow/amber, 0.85 -> orange/red, 1.0 -> bright yellow-white
  const u = Math.max(0, Math.min(1, t));
  if (u < 0.08) return `rgba(6,15,30,${0.08 + u * 2.0})`;
  if (u < 0.30) {
    const k = (u - 0.08) / 0.22;
    return `rgba(${Math.round(10 + k * 14)},${Math.round(45 + k * 120)},${Math.round(115 + k * 90)},${0.30 + k * 0.30})`;
  }
  if (u < 0.60) {
    const k = (u - 0.30) / 0.30;
    return `rgba(${Math.round(24 + k * 215)},${Math.round(165 + k * 30)},${Math.round(205 - k * 165)},${0.55 + k * 0.22})`;
  }
  const k = (u - 0.60) / 0.40;
  return `rgba(${Math.round(239 + k * 16)},${Math.round(195 - k * 105)},${Math.round(40 - k * 25)},${0.76 + k * 0.20})`;
}

function _gaugeSvg(label, valueText, frac, color) {
  const f = Math.max(0, Math.min(1, Number(frac) || 0));
  const r = 20, circ = 2 * Math.PI * r;
  const dash = (f * circ).toFixed(1);
  return `<div style="display:flex;flex-direction:column;align-items:center;min-width:68px;flex:1 1 68px">
    <svg viewBox="0 0 54 54" width="54" height="54" aria-label="${_esc(label)}">
      <circle cx="27" cy="27" r="${r}" fill="none" stroke="#1e293b" stroke-width="5"/>
      <circle cx="27" cy="27" r="${r}" fill="none" stroke="${color}" stroke-width="5"
        stroke-dasharray="${dash} ${circ.toFixed(1)}" stroke-linecap="round"
        transform="rotate(-90 27 27)"/>
      <text x="27" y="30" text-anchor="middle" fill="#e2e8f0" font-size="8.5" font-weight="700">${_esc(valueText)}</text>
    </svg>
    <div style="font-size:9.5px;color:#94a3b8;text-transform:uppercase;letter-spacing:.3px">${_esc(label)}</div>
  </div>`;
}

function drawBookmapCanvas(cv, data, triggerItem) {
  if (!cv || !cv.getContext) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W = Math.max(260, cv.clientWidth || 340);
  const H = 220;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {
    cv.width = Math.round(W * dpr);
    cv.height = Math.round(H * dpr);
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#060b14";
  ctx.fillRect(0, 0, W, H);

  const bars = (data.delta_bars || []).slice(-60);
  const hm = data.heatmap || [];
  const cobB = data.cob?.bids || [];
  const cobA = data.cob?.asks || [];
  const allPx = [];
  for (const b of bars) { allPx.push(b.l, b.h); }
  for (const s of hm) {
    for (const [p] of (s.bids || [])) allPx.push(p);
    for (const [p] of (s.asks || [])) allPx.push(p);
  }
  if (triggerItem && triggerItem.state === "ARMED") {
    for (const k of ["sl_price", "trigger_price", "tp1_price", "tp2_price"]) {
      if (Number(triggerItem[k]) > 0) allPx.push(Number(triggerItem[k]));
    }
  }
  if (!allPx.length) {
    ctx.fillStyle = "#64748b";
    ctx.font = "11px monospace";
    ctx.fillText("waiting for live orderbook + candle data…", 14, H / 2);
    return;
  }

  let lo = Math.min(...allPx), hi = Math.max(...allPx);
  // Keep vertical zoom readable around live price if heatmap is much tighter than 60h bars
  const mid = Number(data.price || (bars.length ? bars[bars.length - 1].c : (lo + hi) / 2));
  if (bars.length && hi > lo) {
    const bLo = Math.min(...bars.map(b => b.l));
    const bHi = Math.max(...bars.map(b => b.h));
    lo = Math.min(bLo, mid * 0.994);
    hi = Math.max(bHi, mid * 1.006);
  }
  const pad = Math.max((hi - lo) * 0.08, mid * 0.0008);
  lo -= pad; hi += pad;

  const cobW = 48;
  const chartW = W - cobW - 44;
  const yOf = p => 8 + (1 - (p - lo) / Math.max(hi - lo, 1e-9)) * (H - 18);

  // 1. Resting liquidity heatmap bands (Bookmap style behind candles)
  let maxQ = 1e-9;
  for (const s of hm) {
    for (const [, q] of (s.bids || [])) if (q > maxQ) maxQ = q;
    for (const [, q] of (s.asks || [])) if (q > maxQ) maxQ = q;
  }
  for (const x of cobB) if (x.qty > maxQ) maxQ = x.qty;
  for (const x of cobA) if (x.qty > maxQ) maxQ = x.qty;

  if (hm.length > 0) {
    const sliceX0 = chartW * 0.35;
    const sliceW = Math.max(3, (chartW - sliceX0) / hm.length);
    for (let i = 0; i < hm.length; i++) {
      const s = hm[i];
      const x = sliceX0 + i * sliceW;
      for (const [p, q] of (s.bids || [])) {
        if (p < lo || p > hi) continue;
        ctx.fillStyle = _heatColor(Math.sqrt(q / maxQ));
        ctx.fillRect(x, yOf(p) - 2, sliceW + 0.6, 4);
      }
      for (const [p, q] of (s.asks || [])) {
        if (p < lo || p > hi) continue;
        ctx.fillStyle = _heatColor(Math.sqrt(q / maxQ));
        ctx.fillRect(x, yOf(p) - 2, sliceW + 0.6, 4);
      }
    }
  } else if (cobB.length || cobA.length) {
    // Single resting-depth horizontal glow bands until multiple WS slices arrive
    for (const lv of cobB.concat(cobA)) {
      if (lv.price < lo || lv.price > hi) continue;
      ctx.fillStyle = _heatColor(Math.sqrt(lv.qty / maxQ));
      ctx.fillRect(chartW * 0.25, yOf(lv.price) - 1.5, chartW * 0.75, 3);
    }
  }

  // 2. Grid lines & price axis labels
  ctx.strokeStyle = "rgba(148,163,184,0.12)";
  ctx.fillStyle = "#64748b";
  ctx.font = "9px monospace";
  for (let g = 0; g <= 4; g++) {
    const gp = lo + (hi - lo) * (g / 4);
    const gy = yOf(gp);
    ctx.beginPath();
    ctx.moveTo(0, gy);
    ctx.lineTo(chartW, gy);
    ctx.stroke();
    ctx.fillText(_fmtP(gp, gp > 100 ? 0 : 2), chartW + cobW + 3, gy + 3);
  }

  // 3. Real candlesticks overlaid crisply on top of liquidity heatmap
  if (bars.length) {
    const step = chartW / bars.length;
    const cw = Math.max(2, step * 0.62);
    for (let i = 0; i < bars.length; i++) {
      const b = bars[i];
      const cx = i * step + step / 2;
      const bull = b.c >= b.o;
      ctx.strokeStyle = bull ? "#22c98a" : "#f43f5e";
      ctx.fillStyle = bull ? "rgba(34,201,138,0.88)" : "rgba(244,63,94,0.88)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx, yOf(b.h));
      ctx.lineTo(cx, yOf(b.l));
      ctx.stroke();
      const yO = yOf(b.o), yC = yOf(b.c);
      const top = Math.min(yO, yC), bh = Math.max(1.2, Math.abs(yC - yO));
      ctx.fillRect(cx - cw / 2, top, cw, bh);
    }
  }

  // 4. Malaysian SNR key horizontal levels (WHERE)
  for (const z of (data.malaysian_snr?.zones || []).slice(0, 6)) {
    if (z.price < lo || z.price > hi) continue;
    const zy = yOf(z.price);
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = z.kind === "support" ? "rgba(34,201,138,0.55)" : "rgba(249,115,22,0.55)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, zy);
    ctx.lineTo(chartW, zy);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = z.kind === "support" ? "#4ade80" : "#fb923c";
    ctx.font = "8.5px monospace";
    ctx.fillText(`${z.role}${z.fresh ? "*" : ""}`, 4, zy - 2);
  }

  // 5. Armed/Active Trigger TP1–TP4 / ENTRY / SL lines if in frame
  if (triggerItem && (triggerItem.state === "ARMED" || triggerItem.state === "ACTIVE")) {
    const lines = [
      ["ENTRY", triggerItem.trigger_price ?? triggerItem.entry, "#38bdf8"],
      ["SL", triggerItem.sl_price, "#ef4444"],
      ["TP1", triggerItem.tp1_price, "#22c98a"],
      ["TP2", triggerItem.tp2_price, "#10b981"],
      ["TP3", triggerItem.tp3_price, "#34d399"],
      ["TP4", triggerItem.tp4_price, "#facc15"],
    ];
    for (const [lbl, val, col] of lines) {
      const p = Number(val);
      if (!(p >= lo && p <= hi)) continue;
      const ly = yOf(p);
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = lbl === "SL" || lbl === "ENTRY" ? 1.4 : 1.1;
      ctx.setLineDash(lbl === "ENTRY" ? [] : [4, 2]);
      ctx.beginPath();
      ctx.moveTo(0, ly);
      ctx.lineTo(chartW, ly);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = col;
      ctx.font = "bold 9px monospace";
      ctx.fillText(`${lbl} ${_fmtP(p, p > 100 ? 0 : 2)}`, chartW - 88, ly - 2);
    }
  }

  // 6. Live COB Resting Depth Profile bars on right (Bookmap right strip)
  ctx.fillStyle = "rgba(15,23,42,0.85)";
  ctx.fillRect(chartW + 1, 0, cobW - 2, H);
  for (const b of cobB) {
    if (b.price < lo || b.price > hi) continue;
    const bw = Math.max(2, (b.qty / maxQ) * (cobW - 6));
    ctx.fillStyle = "rgba(34,201,138,0.82)";
    ctx.fillRect(chartW + 2, yOf(b.price) - 1.5, bw, 3);
  }
  for (const a of cobA) {
    if (a.price < lo || a.price > hi) continue;
    const bw = Math.max(2, (a.qty / maxQ) * (cobW - 6));
    ctx.fillStyle = "rgba(244,63,94,0.82)";
    ctx.fillRect(chartW + 2, yOf(a.price) - 1.5, bw, 3);
  }
  ctx.fillStyle = "#94a3b8";
  ctx.font = "8px monospace";
  ctx.fillText("COB", chartW + 14, 10);

  // Live price tag
  if (mid >= lo && mid <= hi) {
    const my = yOf(mid);
    ctx.fillStyle = "#38bdf8";
    ctx.fillRect(chartW + cobW, my - 6, 44, 12);
    ctx.fillStyle = "#060b14";
    ctx.font = "bold 8.5px monospace";
    ctx.fillText(_fmtP(mid, mid > 100 ? 0 : 2), chartW + cobW + 2, my + 3);
  }
}

function drawCvdCanvas(cv, data) {
  if (!cv || !cv.getContext) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W = Math.max(260, cv.clientWidth || 340);
  const H = 88;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {
    cv.width = Math.round(W * dpr);
    cv.height = Math.round(H * dpr);
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#070d18";
  ctx.fillRect(0, 0, W, H);
  const bars = (data.delta_bars || []).slice(-60);
  if (!bars.length) return;

  const cvds = bars.map(b => b.cvd);
  const cLo = Math.min(...cvds), cHi = Math.max(...cvds);
  const maxAbsD = Math.max(...bars.map(b => Math.abs(b.delta)), 1e-9);
  const step = W / bars.length;

  // Per-bar aggressive delta histogram (bottom 45%)
  const midY = H * 0.65;
  for (let i = 0; i < bars.length; i++) {
    const d = bars[i].delta;
    const bh = (Math.abs(d) / maxAbsD) * (H * 0.28);
    ctx.fillStyle = d >= 0 ? "rgba(34,201,138,0.45)" : "rgba(244,63,94,0.45)";
    ctx.fillRect(i * step + 1, d >= 0 ? midY - bh : midY, Math.max(1.5, step - 2), Math.max(1, bh));
  }

  // CVD line (Bookmap gold/cyan trace)
  ctx.strokeStyle = "#facc15";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (let i = 0; i < bars.length; i++) {
    const x = i * step + step / 2;
    const y = 10 + (1 - (bars[i].cvd - cLo) / Math.max(cHi - cLo, 1e-9)) * (H - 22);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  const last = bars[bars.length - 1];
  ctx.fillStyle = "#cbd5e1";
  ctx.font = "9px monospace";
  ctx.fillText(`CVD (taker_buy_base): ${last.cvd >= 0 ? "+" : ""}${_fmtP(last.cvd, 1)}  |  Δ1h: ${last.delta >= 0 ? "+" : ""}${_fmtP(last.delta, 1)} (${last.delta_pct >= 0 ? "+" : ""}${last.delta_pct}%)`, 6, 11);
}

let _ofReqSeq = 0;

function _clearOrderFlowUi(msg, sym) {
  const meta = document.getElementById("of-meta");
  const gaugesEl = document.getElementById("of-gauges");
  const fpEl = document.getElementById("of-footprint");
  const snrEl = document.getElementById("of-snr-strip");
  if (meta) meta.textContent = `${sym} · ${msg}`;
  if (gaugesEl) gaugesEl.innerHTML = `<div class="dim" style="padding:6px">${_esc(msg)}</div>`;
  if (fpEl) fpEl.innerHTML = `<div class="dim" style="padding:6px">${_esc(msg)}</div>`;
  if (snrEl) snrEl.innerHTML = `<span class="dim">${_esc(msg)}</span>`;
  for (const id of ["of-heatmap-cv", "of-cvd-cv"]) {
    const cv = document.getElementById(id);
    if (cv && cv.getContext) {
      const ctx = cv.getContext("2d");
      ctx.clearRect(0, 0, cv.width || 0, cv.height || 0);
    }
  }
}

export async function loadOrderFlowPanel(symbol, triggerItems) {
  const wrap = document.getElementById("of-panel");
  if (!wrap) return;
  const sym = String(symbol || "BTC").toUpperCase();
  const reqId = ++_ofReqSeq;
  const meta = document.getElementById("of-meta");
  const gaugesEl = document.getElementById("of-gauges");
  const fpEl = document.getElementById("of-footprint");
  const snrEl = document.getElementById("of-snr-strip");
  try {
    const r = await fetch(`/api/orderflow/${encodeURIComponent(sym)}?limit=60`);
    if (reqId !== _ofReqSeq) return;
    if (!r.ok) {
      _clearOrderFlowUi(`OrderFlow unavailable (HTTP ${r.status})`, sym);
      return;
    }
    const d = await r.json();
    if (reqId !== _ofReqSeq) return;
    const gotSym = String(d?.symbol || "").toUpperCase().replace(/USDT$/, "");
    if (!d?.ok || (gotSym && gotSym !== sym)) {
      _clearOrderFlowUi(`stale/mismatched OrderFlow response (${gotSym || d?.error || "error"})`, sym);
      return;
    }
    const g = d.gauges || {};
    if (meta) {
      meta.textContent = `${sym} · depth:${d.sources?.depth || "—"} · fp:${d.sources?.footprint || "—"} · cvd:${d.sources?.delta_cvd || "—"}`;
    }
    const tot = Math.max(Number(g.total_vol) || 0, 1e-9);
    if (gaugesEl) {
      gaugesEl.innerHTML = [
        _gaugeSvg("BID VOL", _fmtP(g.bid_vol || 0, 1), (g.bid_vol || 0) / tot, "#f43f5e"),
        _gaugeSvg("ASK VOL", _fmtP(g.ask_vol || 0, 1), (g.ask_vol || 0) / tot, "#22c98a"),
        _gaugeSvg("TOTAL VOL", _fmtP(g.total_vol || 0, 1), 1.0, "#38bdf8"),
        _gaugeSvg("FP DELTA", `${(g.footprint_delta || 0) >= 0 ? "+" : ""}${_fmtP(g.footprint_delta || 0, 1)}`, Math.min(1, Math.abs(g.imbalance_pct || 0) / 100), (g.footprint_delta || 0) >= 0 ? "#22c98a" : "#f43f5e"),
        _gaugeSvg("BOOK IMB", `${(g.book_imbalance_pct || 0) >= 0 ? "+" : ""}${Number(g.book_imbalance_pct || 0).toFixed(0)}%`, Math.min(1, Math.abs(g.book_imbalance_pct || 0) / 60), (g.book_imbalance_pct || 0) >= 0 ? "#22c98a" : "#fb923c"),
      ].join("");
    }
    const trigItem = (Array.isArray(triggerItems) ? triggerItems : []).find(x => x.asset === sym);
    drawBookmapCanvas(document.getElementById("of-heatmap-cv"), d, trigItem);
    drawCvdCanvas(document.getElementById("of-cvd-cv"), d);

    // Sierra-style Footprint Ladder (BID × ASK, POC + Imbalance highlights)
    if (fpEl) {
      const lvls = d.footprint?.levels || [];
      if (!lvls.length) {
        fpEl.innerHTML = `<div class="dim" style="padding:6px">no live aggTrades yet</div>`;
      } else {
        fpEl.innerHTML = `<div style="overflow-x:auto"><table class="tbl" style="font-size:10px;width:100%">
          <thead><tr><th>PRICE</th><th style="color:#f87171">BID (SELL)</th><th style="color:#4ade80">ASK (BUY)</th><th>Δ</th></tr></thead>
          <tbody>${lvls.slice(0, 14).map(lv => {
            const bg = lv.is_poc ? "background:rgba(250,204,21,0.16);" : `background:rgba(56,189,248,${(lv.heat * 0.10).toFixed(2)});`;
            const dCol = lv.delta >= 0 ? "#4ade80" : "#f87171";
            const imbTag = lv.imbalance === "ASK_IMB" ? "▲" : (lv.imbalance === "BID_IMB" ? "▼" : "");
            return `<tr style="${bg}">
              <td>${lv.is_poc ? "<b>POC</b> " : ""}${_fmtP(lv.price, lv.price > 100 ? 1 : 3)}</td>
              <td style="color:#fca5a5">${_fmtP(lv.bid_vol, 2)}</td>
              <td style="color:#86efac">${_fmtP(lv.ask_vol, 2)}</td>
              <td style="color:${dCol};font-weight:700">${lv.delta >= 0 ? "+" : ""}${_fmtP(lv.delta, 2)} ${imbTag}</td>
            </tr>`;
          }).join("")}</tbody></table></div>`;
      }
    }

    if (snrEl) {
      const snr = d.malaysian_snr || {};
      const divCol = g.cvd_divergence === "bullish_absorption" ? "#4ade80" : (g.cvd_divergence === "bearish_exhaustion" ? "#f87171" : "#94a3b8");
      snrEl.innerHTML = `<span><b>y_zhe_ Confluence:</b> ${_esc(snr.y_zhe_note || "—")}</span> · <span style="color:${divCol}">CVD: ${_esc(g.cvd_divergence || "none")}</span> · <span>24h Δ bias: <b>${Number(g.bar_24h_bias || 0) >= 0 ? "+" : ""}${Number(g.bar_24h_bias || 0).toFixed(2)}</b></span>`;
    }
  } catch (e) {
    if (reqId !== _ofReqSeq) return;
    _clearOrderFlowUi(`OrderFlow error: ${e.message || e}`, sym);
  }
}

export async function loadForexFactoryCalendar() {
  const box = document.getElementById("nw-macro-body");
  const meta = document.getElementById("nw-macro-meta");
  if (!box) return;
  try {
    const r = await fetch("/api/news/macro-calendar");
    const d = await r.json();
    if (!r.ok || !d.events) {
      box.innerHTML = `<div class="dim" style="padding:4px">Forex Factory unavailable (${_esc(d.error || r.status)})</div>`;
      return;
    }
    if (meta) {
      meta.textContent = `${d.source || "Forex Factory"} · ${d.status || "cache"} · ${d.count || 0} USD High/Med · refresh ${d.refresh_interval_min || 60}m`;
    }
    const banner = d.pre_event_caution
      ? `<div style="margin:4px 0 6px;padding:5px 8px;border:1px solid #f59e0b;border-radius:6px;background:rgba(245,158,11,0.12);color:#fbbf24;font-size:11px"><b>⚠ PRE-EVENT CAUTION:</b> ${_esc(d.next_high_event)} in ${Math.max(0, Number(d.next_high_minutes || 0)).toFixed(0)} min</div>`
      : (d.next_high_event ? `<div class="dim" style="font-size:11px;margin:2px 0 6px">Next High-Impact USD: <b>${_esc(d.next_high_event)}</b> (${Number(d.next_high_minutes || 0) >= 0 ? `in ${(Number(d.next_high_minutes) / 60).toFixed(1)}h` : "passed"})</div>` : "");
    const evs = (d.events || []).slice(0, 14);
    box.innerHTML = banner + (evs.length
      ? `<div style="overflow-x:auto"><table class="tbl" style="font-size:10.5px;width:100%">
          <thead><tr><th>TIME UTC</th><th>IMPACT</th><th>EVENT</th><th>FCST / PREV</th><th>IN</th></tr></thead>
          <tbody>${evs.map(ev => {
            const ic = ev.impact === "High" ? "#f87171" : "#fbbf24";
            const m = Number(ev.minutes_until);
            const inTxt = Number.isFinite(m) ? (m < 0 ? `${Math.round(Math.abs(m))}m ago` : (m < 120 ? `${Math.round(m)}m` : `${(m / 60).toFixed(1)}h`)) : "—";
            return `<tr>
              <td class="dim">${_esc(String(ev.date_utc || "").slice(5, 16))}</td>
              <td><b style="color:${ic}">${_esc(ev.impact)}</b></td>
              <td>${ev.key_macro ? "★ " : ""}${_esc(ev.title)}</td>
              <td class="dim">${_esc(ev.forecast || "—")} / ${_esc(ev.previous || "—")}</td>
              <td>${_esc(inTxt)}</td>
            </tr>`;
          }).join("")}</tbody></table></div>`
      : `<div class="dim">no upcoming USD High/Medium events in weekly feed</div>`);
  } catch (e) {
    box.innerHTML = `<div class="dim">Forex Factory error: ${_esc(e.message || e)}</div>`;
  }
}

export function renderMalaysianSnrPanel(paReport) {
  const el = document.getElementById("pa-msnr-body");
  if (!el) return;
  const snr = paReport?.malaysian_snr;
  if (!snr || !snr.zones) {
    el.innerHTML = `<div class="dim">no Malaysian SNR zones loaded</div>`;
    return;
  }
  const setup = snr.active_setup
    ? `<div style="padding:4px 8px;margin-bottom:6px;border-radius:6px;border:1px solid #22c98a;background:rgba(34,201,138,0.12);font-size:11px"><b>CONFLUENCE SETUP:</b> ${_esc(snr.active_setup.reason)}</div>`
    : `<div class="dim" style="font-size:11px;margin-bottom:6px">${_esc(snr.y_zhe_note || "")}</div>`;
  el.innerHTML = setup + `<div style="overflow-x:auto"><table class="tbl" style="font-size:10.5px;width:100%">
    <thead><tr><th>ROLE</th><th>ZONE</th><th>DIST</th><th>FRESH</th><th>OF CONF</th><th>SCORE</th></tr></thead>
    <tbody>${snr.zones.slice(0, 8).map(z => {
      const col = z.kind === "support" ? "#4ade80" : "#fb923c";
      return `<tr>
        <td><b style="color:${col}">${_esc(z.role)}</b>${z.flipped ? " ↻" : ""}</td>
        <td>${_fmtP(z.price, z.price > 100 ? 1 : 3)}</td>
        <td class="dim">${Number(z.dist_bps || 0) >= 0 ? "+" : ""}${Number(z.dist_bps || 0).toFixed(0)}bp</td>
        <td>${z.fresh ? "<span style='color:#4ade80'>FRESH</span>" : `<span class="dim">${z.touches}t</span>`}</td>
        <td>${Number(z.orderflow_confirm || 0).toFixed(2)}</td>
        <td><b>${Number(z.score || 0).toFixed(2)}</b></td>
      </tr>`;
    }).join("")}</tbody></table></div>`;
}
