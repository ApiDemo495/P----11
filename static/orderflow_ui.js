// Institutional Interactive Multi-Bar Bid×Ask Footprint Cluster Chart,
// Bookmap-Style Resting Liquidity Heatmap, CVD Subchart, Gauges,
// Malaysian SNR Panel, and Forex Factory Macro Calendar UI.
// Zero fake data — renders strictly from live backend endpoints:
//   - GET /api/orderflow/{symbol}?limit=60&tf=1m|5m|15m|1h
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

function _fmtQty(v) {
  const x = Number(v);
  if (!Number.isFinite(x)) return "0";
  if (x >= 1000) return (x / 1000).toFixed(1) + "K";
  if (x >= 100) return x.toFixed(0);
  if (x >= 10) return x.toFixed(1);
  if (x >= 1) return x.toFixed(2);
  return x.toFixed(3);
}

function _heatColor(t) {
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
  return `<div style="display:flex;flex-direction:column;align-items:center;min-width:64px;flex:1 1 64px">
    <svg viewBox="0 0 54 54" width="50" height="50" aria-label="${_esc(label)}">
      <circle cx="27" cy="27" r="${r}" fill="none" stroke="#1e293b" stroke-width="5"/>
      <circle cx="27" cy="27" r="${r}" fill="none" stroke="${color}" stroke-width="5"
        stroke-dasharray="${dash} ${circ.toFixed(1)}" stroke-linecap="round"
        transform="rotate(-90 27 27)"/>
      <text x="27" y="30" text-anchor="middle" fill="#e2e8f0" font-size="8.2" font-weight="700">${_esc(valueText)}</text>
    </svg>
    <div style="font-size:9px;color:#94a3b8;text-transform:uppercase;letter-spacing:.3px">${_esc(label)}</div>
  </div>`;
}

// ── Interactive Footprint Cluster Chart State ─────────────────────────────
let _fpTf = "1m";
let _fpBarsVisible = 5;        // mobile-readable crisp cluster candles by default
let _fpPanRight = 0;           // 0 = pinned to newest live bar
let _fpLastData = null;
let _fpLastSym = "BTC";
let _fpHoverCell = null;       // {barIdx, level, mx, my}
let _fpDragX = null;
let _fpReqSeq = 0;
let _fpEventsBound = false;

function _fpColorForSide(isAsk, heat, isImb) {
  // Inspired by institutional cluster footprint charts:
  // crisp emerald/lime for ask aggression, rose/crimson for bid aggression
  const h = Math.max(0.05, Math.min(1, Number(heat) || 0));
  if (isAsk) {
    if (isImb) return h > 0.55 ? "#16a34a" : "#22c55e";
    return `rgba(34,197,94,${(0.14 + h * 0.42).toFixed(2)})`;
  }
  if (isImb) return h > 0.55 ? "#dc2626" : "#ef4444";
  return `rgba(239,68,68,${(0.14 + h * 0.42).toFixed(2)})`;
}

function drawFootprintClusterCanvas(cv, data) {
  if (!cv || !cv.getContext) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W = Math.max(290, cv.clientWidth || 350);
  const H = W < 480 ? 350 : 410;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {
    cv.width = Math.round(W * dpr);
    cv.height = Math.round(H * dpr);
    cv.style.height = H + "px";
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#0b1019";
  ctx.fillRect(0, 0, W, H);

  const fpb = data?.footprint_bars || {};
  const allBars = Array.isArray(fpb.bars) ? fpb.bars : [];
  if (!allBars.length) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px monospace";
    ctx.fillText("loading live Binance aggTrades footprint clusters…", 14, H / 2);
    return;
  }

  const visCount = Math.max(2, Math.min(allBars.length, _fpBarsVisible));
  const maxPan = Math.max(0, allBars.length - visCount);
  _fpPanRight = Math.max(0, Math.min(maxPan, _fpPanRight));
  const endIdx = allBars.length - _fpPanRight;
  const startIdx = Math.max(0, endIdx - visCount);
  const bars = allBars.slice(startIdx, endIdx);

  const axisW = 54;
  const footerH = 38;
  const topPad = 18;
  const plotW = W - axisW - 4;
  const plotH = H - topPad - footerH;

  // Gather visible price range from all levels
  const tick = Number(fpb.tick) || 1;
  let lo = Infinity, hi = -Infinity;
  for (const b of bars) {
    for (const lv of (b.levels || [])) {
      if (lv.price < lo) lo = lv.price;
      if (lv.price > hi) hi = lv.price;
    }
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
    lo = Math.min(...bars.map(b => b.l));
    hi = Math.max(...bars.map(b => b.h));
  }
  lo -= tick * 0.8;
  hi += tick * 0.8;
  const pSpan = Math.max(hi - lo, tick);
  const rowCountEst = Math.max(8, Math.round(pSpan / Math.max(tick, 1e-9)));
  const rowH = Math.max(10, Math.min(18, plotH / Math.min(34, rowCountEst)));
  const yOf = p => topPad + ((hi - p) / pSpan) * plotH;

  // Subtle horizontal grid + right-side price axis
  ctx.strokeStyle = "rgba(148,163,184,0.08)";
  ctx.fillStyle = "#64748b";
  ctx.font = "9px monospace";
  const nGrid = 7;
  for (let g = 0; g <= nGrid; g++) {
    const gp = lo + (pSpan * g) / nGrid;
    const gy = yOf(gp);
    ctx.beginPath();
    ctx.moveTo(0, gy);
    ctx.lineTo(plotW, gy);
    ctx.stroke();
    ctx.fillText(_fmtP(gp, gp >= 1000 ? 0 : (gp >= 10 ? 1 : 3)), plotW + 4, gy + 3);
  }

  // Bar layout: [left candle dir rail] [BID cell | ASK cell] [mini vol profile histogram]
  const colW = plotW / bars.length;
  const gap = Math.max(3, Math.min(6, colW * 0.06));
  const innerW = colW - gap;
  const profW = Math.max(10, Math.min(26, innerW * 0.22));
  const railW = 4;
  const cellAreaW = Math.max(36, innerW - profW - railW - 2);
  const bidW = cellAreaW * 0.5;
  const askW = cellAreaW * 0.5;
  const fontSize = cellAreaW >= 62 ? 8.5 : (cellAreaW >= 46 ? 7.4 : 6.4);

  // Header legend strip
  ctx.fillStyle = "#94a3b8";
  ctx.font = "bold 8.5px monospace";
  ctx.fillText(`FOOTPRINT ${data.symbol} · ${fpb.tf || _fpTf} · ${fpb.n_trades || 0} trades · tick ${_fmtP(tick, tick >= 1 ? 1 : 4)}`, 6, 11);

  const hitBoxes = [];

  for (let i = 0; i < bars.length; i++) {
    const b = bars[i];
    const x0 = i * colW + gap * 0.5;
    const xRail = x0;
    const xCells = x0 + railW + 1;
    const xProf = xCells + cellAreaW + 1;
    const bull = b.c >= b.o;

    // 1. Dark cluster column backdrop
    const yTop = yOf(b.h + tick * 0.4);
    const yBot = yOf(b.l - tick * 0.4);
    ctx.fillStyle = "rgba(15,23,42,0.58)";
    ctx.fillRect(xCells, yTop, cellAreaW + profW + 1, Math.max(rowH, yBot - yTop));

    // 2. Left candle direction wick + body bar
    ctx.fillStyle = bull ? "rgba(34,197,94,0.35)" : "rgba(239,68,68,0.35)";
    ctx.fillRect(xRail + 1, yOf(b.h), 2, Math.max(2, yOf(b.l) - yOf(b.h)));
    const yo = yOf(b.o), yc = yOf(b.c);
    ctx.fillStyle = bull ? "#22c55e" : "#ef4444";
    ctx.fillRect(xRail, Math.min(yo, yc), railW, Math.max(3, Math.abs(yc - yo)));

    // 3. Draw each Bid × Ask price cluster cell + right-side mini volume profile bar
    for (const lv of (b.levels || [])) {
      const cy = yOf(lv.price) - rowH * 0.5;
      if (cy + rowH < topPad - 2 || cy > topPad + plotH + 2) continue;

      // Bid cell (left — aggressive sells hitting bid)
      ctx.fillStyle = _fpColorForSide(false, lv.bid_vol / Math.max(lv.total, 1e-9) * (0.4 + lv.heat * 0.6), lv.bid_imb);
      ctx.fillRect(xCells, cy, bidW - 0.5, rowH - 0.8);

      // Ask cell (right — aggressive buys lifting ask)
      ctx.fillStyle = _fpColorForSide(true, lv.ask_vol / Math.max(lv.total, 1e-9) * (0.4 + lv.heat * 0.6), lv.ask_imb);
      ctx.fillRect(xCells + bidW + 0.5, cy, askW - 0.5, rowH - 0.8);

      // Center hairline divider
      ctx.fillStyle = "rgba(15,23,42,0.55)";
      ctx.fillRect(xCells + bidW - 0.3, cy, 0.8, rowH - 0.8);

      // Bid × Ask numbers
      ctx.textBaseline = "middle";
      ctx.font = `${lv.bid_imb || lv.is_poc ? "700" : "400"} ${fontSize}px monospace`;
      ctx.textAlign = "right";
      ctx.fillStyle = lv.bid_imb ? "#ffffff" : "#fee2e2";
      ctx.fillText(_fmtQty(lv.bid_vol), xCells + bidW - 2, cy + (rowH - 0.8) / 2);

      ctx.font = `${lv.ask_imb || lv.is_poc ? "700" : "400"} ${fontSize}px monospace`;
      ctx.textAlign = "left";
      ctx.fillStyle = lv.ask_imb ? "#ffffff" : "#dcfce7";
      ctx.fillText(_fmtQty(lv.ask_vol), xCells + bidW + 2.5, cy + (rowH - 0.8) / 2);
      ctx.textAlign = "left";

      // Mini volume profile horizontal histogram bar on right (matches reference!)
      const barLen = Math.max(1.5, Number(lv.vol_frac || 0) * profW);
      if (lv.is_poc) {
        ctx.fillStyle = "#f97316"; // orange POC node
      } else if (lv.ask_imb && !lv.bid_imb) {
        ctx.fillStyle = "#818cf8"; // violet high-imbalance node
      } else if (lv.bid_imb && !lv.ask_imb) {
        ctx.fillStyle = "#fb923c";
      } else {
        ctx.fillStyle = "rgba(251,191,36,0.62)";
      }
      ctx.fillRect(xProf, cy + 0.5, barLen, Math.max(2, rowH - 1.8));

      // Black/gold outline on POC row (classic Sierra/Footprint look!)
      if (lv.is_poc) {
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 1.4;
        ctx.strokeRect(xCells - 0.5, cy - 0.2, cellAreaW + profW + 2, rowH - 0.4);
      }

      hitBoxes.push({ x: xCells, y: cy, w: cellAreaW + profW, h: rowH, bar: b, level: lv });
    }

    // 4. Stacked Imbalance zone box (>=3 consecutive imbalanced rows!)
    for (const st of (b.stacked || [])) {
      const sy1 = yOf(st.hi) - rowH * 0.52;
      const sy2 = yOf(st.lo) + rowH * 0.52;
      ctx.strokeStyle = st.side === "BUY" ? "#22c55e" : "#ef4444";
      ctx.lineWidth = 1.8;
      ctx.strokeRect(xCells - 1, sy1, cellAreaW + 2, Math.max(rowH, sy2 - sy1));
    }

    // 5. Absorption badge above/below bar
    if (b.absorption) {
      ctx.fillStyle = b.absorption === "BULL_ABSORB" ? "#4ade80" : "#fb7185";
      ctx.font = "bold 7px monospace";
      ctx.textAlign = "center";
      ctx.fillText(b.absorption === "BULL_ABSORB" ? "ABS▲" : "ABS▼", xCells + cellAreaW / 2, Math.max(topPad + 7, yTop - 3));
      ctx.textAlign = "left";
    }

    // 6. Bar footer: time, bar Delta, Total Vol
    const dtObj = new Date(b.t);
    const hh = String(dtObj.getHours()).padStart(2, "0");
    const mm = String(dtObj.getMinutes()).padStart(2, "0");
    const dCol = b.delta >= 0 ? "#4ade80" : "#f87171";
    ctx.textAlign = "center";
    ctx.fillStyle = "#94a3b8";
    ctx.font = "8px monospace";
    ctx.fillText(`${hh}:${mm}`, xCells + cellAreaW / 2, H - 26);
    ctx.fillStyle = dCol;
    ctx.font = "bold 8px monospace";
    ctx.fillText(`Δ${b.delta >= 0 ? "+" : ""}${_fmtQty(b.delta)}`, xCells + cellAreaW / 2, H - 15);
    ctx.fillStyle = "#64748b";
    ctx.font = "7.2px monospace";
    ctx.fillText(`V:${_fmtQty(b.total_vol)}`, xCells + cellAreaW / 2, H - 5);
    ctx.textAlign = "left";
  }

  // Live current price dashed line + right-axis tag
  const curPx = Number(data.price || 0);
  if (curPx >= lo && curPx <= hi) {
    const py = yOf(curPx);
    ctx.save();
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(0, py);
    ctx.lineTo(plotW, py);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "#38bdf8";
    ctx.fillRect(plotW + 1, py - 6.5, axisW - 2, 13);
    ctx.fillStyle = "#060b14";
    ctx.font = "bold 8.5px monospace";
    ctx.fillText(_fmtP(curPx, curPx >= 1000 ? 0 : (curPx >= 10 ? 1 : 3)), plotW + 3, py + 0.5);
  }

  cv._fpHitBoxes = hitBoxes;

  // Hover tooltip overlay
  if (_fpHoverCell) {
    const { level: lv, bar: b, mx, my } = _fpHoverCell;
    const lines = [
      `Px ${_fmtP(lv.price, tick >= 1 ? 1 : 4)}${lv.is_poc ? " [POC]" : ""}`,
      `Bid(Sell): ${_fmtQty(lv.bid_vol)}  Ask(Buy): ${_fmtQty(lv.ask_vol)}`,
      `Δ: ${lv.delta >= 0 ? "+" : ""}${_fmtQty(lv.delta)}  Vol: ${_fmtQty(lv.total)} (${lv.trades}t)`,
      `Bar Δ: ${b.delta >= 0 ? "+" : ""}${_fmtQty(b.delta)} (${b.delta_pct}%)`,
    ];
    if (lv.ask_imb) lines.push("▲ Diagonal 3:1 BUY imbalance");
    if (lv.bid_imb) lines.push("▼ Diagonal 3:1 SELL imbalance");
    ctx.font = "9px monospace";
    const tw = Math.max(...lines.map(s => ctx.measureText(s).width)) + 14;
    const th = lines.length * 12 + 8;
    const tx = mx + 12 + tw > W ? Math.max(4, mx - tw - 10) : mx + 12;
    const ty = my + 12 + th > H ? Math.max(4, my - th - 10) : my + 12;
    ctx.fillStyle = "rgba(9,13,22,0.95)";
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1;
    ctx.fillRect(tx, ty, tw, th);
    ctx.strokeRect(tx, ty, tw, th);
    ctx.fillStyle = "#e2e8f0";
    ctx.textBaseline = "top";
    lines.forEach((ln, idx) => ctx.fillText(ln, tx + 7, ty + 5 + idx * 12));
  }
}

function drawBookmapCanvas(cv, data, triggerItem) {
  if (!cv || !cv.getContext) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W = Math.max(260, cv.clientWidth || 340);
  const H = 175;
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
  for (const b of bars) allPx.push(b.l, b.h);
  for (const s of hm) {
    for (const [p] of (s.bids || [])) allPx.push(p);
    for (const [p] of (s.asks || [])) allPx.push(p);
  }
  if (!allPx.length) {
    ctx.fillStyle = "#64748b";
    ctx.font = "11px monospace";
    ctx.fillText("waiting for live orderbook + candle data…", 14, H / 2);
    return;
  }
  let lo = Math.min(...allPx), hi = Math.max(...allPx);
  const mid = Number(data.price || (bars.length ? bars[bars.length - 1].c : (lo + hi) / 2));
  if (bars.length && hi > lo) {
    lo = Math.min(...bars.map(b => b.l), mid * 0.994);
    hi = Math.max(...bars.map(b => b.h), mid * 1.006);
  }
  const pad = Math.max((hi - lo) * 0.08, mid * 0.0008);
  lo -= pad; hi += pad;
  const cobW = 48, chartW = W - cobW - 44;
  const yOf = p => 8 + (1 - (p - lo) / Math.max(hi - lo, 1e-9)) * (H - 18);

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
      const s = hm[i], x = sliceX0 + i * sliceW;
      for (const [p, q] of (s.bids || [])) if (p >= lo && p <= hi) { ctx.fillStyle = _heatColor(Math.sqrt(q / maxQ)); ctx.fillRect(x, yOf(p) - 2, sliceW + 0.6, 4); }
      for (const [p, q] of (s.asks || [])) if (p >= lo && p <= hi) { ctx.fillStyle = _heatColor(Math.sqrt(q / maxQ)); ctx.fillRect(x, yOf(p) - 2, sliceW + 0.6, 4); }
    }
  }
  ctx.strokeStyle = "rgba(148,163,184,0.12)";
  ctx.fillStyle = "#64748b";
  ctx.font = "9px monospace";
  for (let g = 0; g <= 4; g++) {
    const gp = lo + (hi - lo) * (g / 4), gy = yOf(gp);
    ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(chartW, gy); ctx.stroke();
    ctx.fillText(_fmtP(gp, gp > 100 ? 0 : 2), chartW + cobW + 3, gy + 3);
  }
  if (bars.length) {
    const step = chartW / bars.length, cw = Math.max(2, step * 0.62);
    for (let i = 0; i < bars.length; i++) {
      const b = bars[i], cx = i * step + step / 2, bull = b.c >= b.o;
      ctx.strokeStyle = bull ? "#22c98a" : "#f43f5e";
      ctx.fillStyle = bull ? "rgba(34,201,138,0.88)" : "rgba(244,63,94,0.88)";
      ctx.beginPath(); ctx.moveTo(cx, yOf(b.h)); ctx.lineTo(cx, yOf(b.l)); ctx.stroke();
      const yO = yOf(b.o), yC = yOf(b.c);
      ctx.fillRect(cx - cw / 2, Math.min(yO, yC), cw, Math.max(1.2, Math.abs(yC - yO)));
    }
  }
  if (triggerItem && (triggerItem.state === "ARMED" || triggerItem.state === "ACTIVE")) {
    for (const [lbl, val, col] of [["ENTRY", triggerItem.trigger_price ?? triggerItem.entry, "#38bdf8"], ["SL", triggerItem.sl_price, "#ef4444"], ["TP1", triggerItem.tp1_price, "#22c98a"], ["TP2", triggerItem.tp2_price, "#10b981"]]) {
      const p = Number(val); if (!(p >= lo && p <= hi)) continue;
      const ly = yOf(p);
      ctx.save(); ctx.strokeStyle = col; ctx.setLineDash(lbl === "ENTRY" ? [] : [4, 2]);
      ctx.beginPath(); ctx.moveTo(0, ly); ctx.lineTo(chartW, ly); ctx.stroke(); ctx.restore();
      ctx.fillStyle = col; ctx.font = "bold 8.5px monospace"; ctx.fillText(`${lbl} ${_fmtP(p, p > 100 ? 0 : 2)}`, 4, ly - 2);
    }
  }
  ctx.fillStyle = "rgba(15,23,42,0.85)"; ctx.fillRect(chartW + 1, 0, cobW - 2, H);
  for (const b of cobB) if (b.price >= lo && b.price <= hi) { ctx.fillStyle = "rgba(34,201,138,0.82)"; ctx.fillRect(chartW + 2, yOf(b.price) - 1.5, Math.max(2, (b.qty / maxQ) * (cobW - 6)), 3); }
  for (const a of cobA) if (a.price >= lo && a.price <= hi) { ctx.fillStyle = "rgba(244,63,94,0.82)"; ctx.fillRect(chartW + 2, yOf(a.price) - 1.5, Math.max(2, (a.qty / maxQ) * (cobW - 6)), 3); }
  ctx.fillStyle = "#94a3b8"; ctx.font = "8px monospace"; ctx.fillText("COB", chartW + 14, 10);
}

function drawCvdCanvas(cv, data) {
  if (!cv || !cv.getContext) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W = Math.max(260, cv.clientWidth || 340);
  const H = 82;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {
    cv.width = Math.round(W * dpr);
    cv.height = Math.round(H * dpr);
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#070d18";
  ctx.fillRect(0, 0, W, H);
  const fpBars = data?.footprint_bars?.bars || [];
  const bars = fpBars.length >= 3 ? fpBars : (data.delta_bars || []).slice(-60);
  if (!bars.length) return;
  const cvds = bars.map(b => b.cvd);
  const cLo = Math.min(...cvds), cHi = Math.max(...cvds);
  const maxAbsD = Math.max(...bars.map(b => Math.abs(b.delta)), 1e-9);
  const step = W / bars.length, midY = H * 0.65;
  for (let i = 0; i < bars.length; i++) {
    const d = bars[i].delta, bh = (Math.abs(d) / maxAbsD) * (H * 0.28);
    ctx.fillStyle = d >= 0 ? "rgba(34,201,138,0.48)" : "rgba(244,63,94,0.48)";
    ctx.fillRect(i * step + 1, d >= 0 ? midY - bh : midY, Math.max(2, step - 2), Math.max(1, bh));
  }
  ctx.strokeStyle = "#facc15"; ctx.lineWidth = 1.6; ctx.beginPath();
  for (let i = 0; i < bars.length; i++) {
    const x = i * step + step / 2, y = 14 + (1 - (bars[i].cvd - cLo) / Math.max(cHi - cLo, 1e-9)) * (H - 22);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
  const last = bars[bars.length - 1];
  ctx.fillStyle = "#cbd5e1"; ctx.font = "8.5px monospace";
  const srcLbl = fpBars.length >= 3 ? `aggTrade CVD (${_fpTf})` : "taker_buy_base CVD (1h)";
  ctx.fillText(`${srcLbl}: ${last.cvd >= 0 ? "+" : ""}${_fmtQty(last.cvd)} | Δ: ${last.delta >= 0 ? "+" : ""}${_fmtQty(last.delta)}`, 6, 10);
}

function _ensureFootprintToolbar() {
  const fpEl = document.getElementById("of-footprint");
  if (!fpEl || fpEl.dataset.clusterReady === "1") return;
  fpEl.dataset.clusterReady = "1";
  fpEl.innerHTML = `
    <div id="fp-toolbar" style="display:flex;flex-wrap:wrap;gap:4px;align-items:center;justify-content:space-between;margin-bottom:5px;font-size:10px">
      <div style="display:flex;gap:3px;align-items:center">
        ${["1m", "5m", "15m", "1h"].map(tf =>
          `<button class="btn ghost sm fp-tf-btn" data-fptf="${tf}" style="padding:2px 6px;font-size:9.5px${tf === _fpTf ? ";border-color:#38bdf8;color:#38bdf8" : ""}">${tf}</button>`
        ).join("")}
      </div>
      <div style="display:flex;gap:3px;align-items:center">
        <button class="btn ghost sm" id="fp-zoom-in" title="Zoom in (fewer candles)" style="padding:2px 6px;font-size:10px">+</button>
        <button class="btn ghost sm" id="fp-zoom-out" title="Zoom out (more candles)" style="padding:2px 6px;font-size:10px">−</button>
        <button class="btn ghost sm" id="fp-reset" title="Reset view" style="padding:2px 6px;font-size:9.5px">Live</button>
      </div>
    </div>
    <canvas id="of-cluster-cv" style="width:100%;height:350px;display:block;border-radius:6px;border:1px solid #1e293b;cursor:grab;touch-action:none"></canvas>
    <div class="dim" style="font-size:9px;margin-top:3px">Drag to pan · wheel / +− to zoom · hover/tap cell · gold box = POC · green/red outline = 3:1 stacked imbalance</div>
  `;
  _bindFootprintEvents();
}

function _bindFootprintEvents() {
  if (_fpEventsBound) return;
  _fpEventsBound = true;
  document.querySelectorAll(".fp-tf-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      _fpTf = btn.dataset.fptf || "1m";
      _fpPanRight = 0;
      document.querySelectorAll(".fp-tf-btn").forEach(b => {
        const active = b.dataset.fptf === _fpTf;
        b.style.borderColor = active ? "#38bdf8" : "";
        b.style.color = active ? "#38bdf8" : "";
      });
      loadOrderFlowPanel(_fpLastSym);
    });
  });
  const zi = document.getElementById("fp-zoom-in");
  const zo = document.getElementById("fp-zoom-out");
  const rs = document.getElementById("fp-reset");
  if (zi) zi.addEventListener("click", () => { _fpBarsVisible = Math.max(2, _fpBarsVisible - 1); drawFootprintClusterCanvas(document.getElementById("of-cluster-cv"), _fpLastData); });
  if (zo) zo.addEventListener("click", () => { _fpBarsVisible = Math.min(14, _fpBarsVisible + 1); drawFootprintClusterCanvas(document.getElementById("of-cluster-cv"), _fpLastData); });
  if (rs) rs.addEventListener("click", () => { _fpPanRight = 0; _fpBarsVisible = 5; _fpHoverCell = null; drawFootprintClusterCanvas(document.getElementById("of-cluster-cv"), _fpLastData); });

  const cv = document.getElementById("of-cluster-cv");
  if (!cv) return;
  cv.addEventListener("wheel", e => {
    e.preventDefault();
    _fpBarsVisible = Math.max(2, Math.min(14, _fpBarsVisible + (e.deltaY > 0 ? 1 : -1)));
    drawFootprintClusterCanvas(cv, _fpLastData);
  }, { passive: false });
  cv.addEventListener("pointerdown", e => { _fpDragX = e.clientX; cv.style.cursor = "grabbing"; });
  window.addEventListener("pointerup", () => { _fpDragX = null; if (cv) cv.style.cursor = "grab"; });
  cv.addEventListener("pointermove", e => {
    const rect = cv.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    if (_fpDragX !== null) {
      const dx = e.clientX - _fpDragX;
      if (Math.abs(dx) >= 28) {
        _fpPanRight += dx > 0 ? 1 : -1;
        _fpDragX = e.clientX;
        drawFootprintClusterCanvas(cv, _fpLastData);
      }
      return;
    }
    const boxes = cv._fpHitBoxes || [];
    const hit = boxes.find(b => mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h);
    _fpHoverCell = hit ? { ...hit, mx, my } : null;
    drawFootprintClusterCanvas(cv, _fpLastData);
  });
  cv.addEventListener("pointerleave", () => { _fpHoverCell = null; drawFootprintClusterCanvas(cv, _fpLastData); });
}

function _clearOrderFlowUi(msg, sym) {
  const meta = document.getElementById("of-meta");
  const gaugesEl = document.getElementById("of-gauges");
  const snrEl = document.getElementById("of-snr-strip");
  if (meta) meta.textContent = `${sym} · ${msg}`;
  if (gaugesEl) gaugesEl.innerHTML = `<div class="dim" style="padding:6px">${_esc(msg)}</div>`;
  if (snrEl) snrEl.innerHTML = `<span class="dim">${_esc(msg)}</span>`;
  _fpLastData = null;
  for (const id of ["of-cluster-cv", "of-heatmap-cv", "of-cvd-cv"]) {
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
  _ensureFootprintToolbar();
  const sym = String(symbol || "BTC").toUpperCase();
  _fpLastSym = sym;
  const reqId = ++_fpReqSeq;
  const meta = document.getElementById("of-meta");
  const gaugesEl = document.getElementById("of-gauges");
  const snrEl = document.getElementById("of-snr-strip");
  try {
    const r = await fetch(`/api/orderflow/${encodeURIComponent(sym)}?limit=60&tf=${encodeURIComponent(_fpTf)}`);
    if (reqId !== _fpReqSeq) return;
    if (!r.ok) {
      _clearOrderFlowUi(`OrderFlow unavailable (HTTP ${r.status})`, sym);
      return;
    }
    const d = await r.json();
    if (reqId !== _fpReqSeq) return;
    const gotSym = String(d?.symbol || "").toUpperCase().replace(/USDT$/, "");
    if (!d?.ok || (gotSym && gotSym !== sym)) {
      _clearOrderFlowUi(`stale/mismatched OrderFlow response (${gotSym || d?.error || "error"})`, sym);
      return;
    }
    _fpLastData = d;
    const g = d.gauges || {};
    const nBars = (d.footprint_bars?.bars || []).length;
    if (meta) {
      meta.textContent = `${sym} · LIVE · fp:${d.sources?.footprint || "—"} (${nBars} bars) · depth:${d.sources?.depth || "—"} · stacked +${g.stacked_buy_count || 0}/-${g.stacked_sell_count || 0}`;
    }
    const tot = Math.max(Number(g.total_vol) || 0, 1e-9);
    if (gaugesEl) {
      gaugesEl.innerHTML = [
        _gaugeSvg("BID VOL", _fmtQty(g.bid_vol || 0), (g.bid_vol || 0) / tot, "#f43f5e"),
        _gaugeSvg("ASK VOL", _fmtQty(g.ask_vol || 0), (g.ask_vol || 0) / tot, "#22c98a"),
        _gaugeSvg("DELTA", `${(g.footprint_delta || 0) >= 0 ? "+" : ""}${_fmtQty(g.footprint_delta || 0)}`, Math.min(1, Math.abs(g.imbalance_pct || 0) / 100), (g.footprint_delta || 0) >= 0 ? "#22c98a" : "#f43f5e"),
        _gaugeSvg("BOOK IMB", `${(g.book_imbalance_pct || 0) >= 0 ? "+" : ""}${Number(g.book_imbalance_pct || 0).toFixed(0)}%`, Math.min(1, Math.abs(g.book_imbalance_pct || 0) / 60), (g.book_imbalance_pct || 0) >= 0 ? "#22c98a" : "#fb923c"),
        _gaugeSvg("STACKED", `${g.stacked_buy_count || 0}/${g.stacked_sell_count || 0}`, Math.min(1, ((g.stacked_buy_count || 0) + (g.stacked_sell_count || 0)) / 8), (g.stacked_buy_count || 0) >= (g.stacked_sell_count || 0) ? "#22c98a" : "#f43f5e"),
      ].join("");
    }
    drawFootprintClusterCanvas(document.getElementById("of-cluster-cv"), d);
    const trigItem = (Array.isArray(triggerItems) ? triggerItems : []).find(x => x.asset === sym);
    drawBookmapCanvas(document.getElementById("of-heatmap-cv"), d, trigItem);
    drawCvdCanvas(document.getElementById("of-cvd-cv"), d);

    if (snrEl) {
      const snr = d.malaysian_snr || {};
      const divCol = g.cvd_divergence === "bullish_absorption" ? "#4ade80" : (g.cvd_divergence === "bearish_exhaustion" ? "#f87171" : "#94a3b8");
      snrEl.innerHTML = `<span><b>y_zhe_ Confluence:</b> ${_esc(snr.y_zhe_note || "—")}</span> · <span style="color:${divCol}">CVD: ${_esc(g.cvd_divergence || "none")}</span> · <span>24h Δ bias: <b>${Number(g.bar_24h_bias || 0) >= 0 ? "+" : ""}${Number(g.bar_24h_bias || 0).toFixed(2)}</b></span>`;
    }
  } catch (e) {
    if (reqId !== _fpReqSeq) return;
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
