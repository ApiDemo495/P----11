/* ═══════════════════════════════════════════════════════════════════
   PriceChart — one line-chart engine for the whole app (OWN main chart,
   sub-timeframe cards, sparklines, and the probability/fan chart).

   Built from the research in docs/line-chart-research.md. The rules it
   implements, in order:
   1. The price line is the hero: drawn last-but-one, thickest stroke,
      last-point dot + dashed last-price line + filled axis tag.
   2. Axes use Heckbert "nice numbers" (1/2/5×10^k) with precision
      derived from the tick step; time ticks come from a step ladder.
      Zero baseline is NOT forced for prices (line-chart convention).
   3. Direct labelling, no legends: levels are tagged on their lines,
      overlays are labelled at their right end.
   4. The forecast fan never sets the y-range (it is clipped to the
      price-led range); history solid, forecast median dashed, a "NOW"
      divider between fact and projection (Bank of England fan rules).
   5. Volume gets its own sub-pane (≈16% height, 50% alpha) so it can
      never compress the price pane.
   6. Crosshair snaps (magnet) to the nearest real point and reads out
      time · price · Δ vs first visible point · volume.
   7. Missing data breaks the path — gaps are shown as gaps.
   8. Points are LTTB-downsampled to ≈ plot width; rendering is HiDPI
      (devicePixelRatio, capped at 2); the canvas carries an ARIA
      summary for screen readers.
   ═══════════════════════════════════════════════════════════════════ */
"use strict";

const PC_UP = "#26a69a", PC_DN = "#ef5350", PC_GOLD = "#e6b93d";

/* ── Heckbert nice numbers: step of 1/2/5×10^k covering span/target ── */
function pcTickStep(span, target) {
  if (!(span > 0) || !isFinite(span)) return 1;
  const raw = span / Math.max(1, target);
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  const mult = norm >= 7.5 ? 10 : norm >= 3.5 ? 5 : norm >= 1.5 ? 2 : 1;
  return mult * mag;
}
function pcDecimals(step) {
  return Math.min(8, Math.max(0, -Math.floor(Math.log10(step) + 1e-9)));
}
function pcFmt(v, dec) {
  if (!isFinite(v)) return "—";
  const a = Math.abs(v);
  const s = a >= 1000 ? v.toLocaleString("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec })
                      : v.toFixed(dec);
  return s;
}
/* Fit a label into a fixed-width canvas pill: measures the REAL text and
   truncates with an ellipsis instead of letting "EQUILIBRIUM" bleed out of
   the 56 px axis tag on top of its neighbour. */
function pcFitText(g, txt, maxW) {
  let s = String(txt == null ? "" : txt);
  if (g.measureText(s).width <= maxW) return s;
  while (s.length > 1 && g.measureText(s + "…").width > maxW) s = s.slice(0, -1);
  return s.length > 1 ? s + "…" : s;
}
function pcFmtVol(v) {
  if (!isFinite(v)) return "";
  if (v >= 1e9) return (v / 1e9).toFixed(2) + "B";
  if (v >= 1e6) return (v / 1e6).toFixed(2) + "M";
  if (v >= 1e3) return (v / 1e3).toFixed(1) + "K";
  return String(Math.round(v));
}

/* ── Part-2 mandate: badge collision avoidance ──────────────────────
   pcStaggerBadges(items, box) is PURE (node-testable): given the
   preferred top-left of each label pill, it returns a position per
   item such that (a) every placed rect sits fully inside `box` and
   (b) no two placed rects intersect — a 2D Y/X lattice search
   (vertical stagger first, then left-flip). Items that cannot be
   placed without overlap report `placed:false` and are not drawn —
   a dropped label is honest; two overlapping labels are not. */
function pcStaggerBadges(items, box) {
  const out = [];
  const placed = [];
  const eps = 0.5;
  const inside = r => r.x >= box.x0 && r.y >= box.y0
    && r.x + r.w <= box.x1 && r.y + r.h <= box.y1;
  const collide = r => placed.some(q =>
    !(r.x + r.w <= q.x + eps || q.x + q.w <= r.x + eps
      || r.y + r.h <= q.y + eps || q.y + q.h <= r.y + eps));
  for (const it of (items || [])) {
    const w = Math.max(4, Math.round(it.w) || 4);
    const h = Math.max(8, Math.round(it.h) || 8);
    const px = Math.min(Math.max(Math.round(it.x), box.x0), box.x1 - w);
    const py = Math.min(Math.max(Math.round(it.y), box.y0), box.y1 - h);
    let found = null;
    const pitch = h + 3;                       // badge height + gap
    const dxs = [0, -(w + 6), -(w + 14), -(w + 26)];  // stay / shift left
    for (let ring = 0; ring <= 14 && !found; ring++) {
      const dys = ring === 0 ? [0] : [-ring * pitch, ring * pitch];
      for (const dy of dys) {
        for (const dx of dxs) {
          const r = { x: px + dx, y: py + dy, w, h };
          if (inside(r) && !collide(r)) { found = r; break; }
        }
        if (found) break;
      }
    }
    if (found) {
      placed.push(found);
      out.push({ x: found.x, y: found.y, w, h, placed: true });
    } else {
      out.push({ x: px, y: py, w, h, placed: false });
    }
  }
  return out;
}

/* rounded-rect path (roundRect where available — older canvases get
   the arcTo fallback so the pill never throws a draw) */
function pcRoundRect(g, x, y, w, h, r) {
  const rr = Math.min(r, w / 2, h / 2);
  g.beginPath();
  if (typeof g.roundRect === "function") { g.roundRect(x, y, w, h, rr); return; }
  g.moveTo(x + rr, y);
  g.arcTo(x + w, y, x + w, y + h, rr);
  g.arcTo(x + w, y + h, x, y + h, rr);
  g.arcTo(x, y + h, x, y, rr);
  g.arcTo(x, y, x + w, y, rr);
  g.closePath();
}

/* ── LTTB downsampling (Steinarsson): preserve shape at pixel budget ── */
function pcLTTB(pts, threshold) {
  const n = pts.length;
  if (threshold >= n || threshold <= 2) return pts;
  const out = [pts[0]];
  const every = (n - 2) / (threshold - 2);
  let a = 0;
  for (let i = 0; i < threshold - 2; i++) {
    const r0 = Math.floor((i + 1) * every) + 1;
    const r1 = Math.min(Math.floor((i + 2) * every) + 1, n);
    let ax = 0, ay = 0, cnt = 0;
    for (let j = r0; j < r1; j++) { ax += pts[j].t; ay += pts[j].p; cnt++; }
    if (cnt) { ax /= cnt; ay /= cnt; }
    const o0 = Math.floor(i * every) + 1, o1 = Math.floor((i + 1) * every) + 1;
    const A = pts[a];
    let best = o0, bestArea = -1;
    for (let j = o0; j < o1; j++) {
      const area = Math.abs((A.t - ax) * (pts[j].p - A.p) - (A.t - pts[j].t) * (ay - A.p));
      if (area > bestArea) { bestArea = area; best = j; }
    }
    out.push(pts[best]); a = best;
  }
  out.push(pts[n - 1]);
  return out;
}

/* ── time axis: step ladder + span-aware format ── */
const PC_TSTEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 10800, 21600, 43200, 86400, 604800];
function pcTimeTicks(t0, t1, maxLabels) {
  const span = Math.max(1, t1 - t0);
  let step = PC_TSTEPS[PC_TSTEPS.length - 1];
  for (const s of PC_TSTEPS) { if (span / s <= maxLabels) { step = s; break; } }
  const out = [];
  for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) out.push(t);
  return { ticks: out, step };
}
function pcFmtTime(t, span) {
  const d = new Date(t * 1000);
  const hh = String(d.getHours()).padStart(2, "0"), mm = String(d.getMinutes()).padStart(2, "0"),
        ss = String(d.getSeconds()).padStart(2, "0");
  if (span > 129600) return `${d.getDate()} ${d.toLocaleString("en-US", { month: "short" })} ${hh}:${mm}`;
  if (span < 240) return `${hh}:${mm}:${ss}`;
  return `${hh}:${mm}`;
}

class PriceChart {
  constructor(el, opts = {}) {
    this.el = el;
    this.spark = !!opts.spark;
    this.histogram = !!opts.histogram;
    this.cv = document.createElement("canvas");
    this.cv.style.cssText = "display:block;width:100%;height:100%;touch-action:pan-y";
    this.cv.setAttribute("role", "img");
    el.appendChild(this.cv);
    this.model = null;
    this._lines = [];
    this.cross = null;
    this.badges = [];          // last-drawn badge hitboxes (Part 2)
    this.hoverBadge = null;    // badge under the pointer / last tap
    const upd = e => {
      const r = this.cv.getBoundingClientRect();
      this.cross = { x: e.clientX - r.left, y: e.clientY - r.top };
      this._badgeHover(e);
      this.draw();
    };
    this.cv.addEventListener("pointermove", upd);
    this.cv.addEventListener("pointerdown", upd);
    this.cv.addEventListener("pointerleave", () => {
      this.cross = null; this.hoverBadge = null; this.moreHot = false; this.draw();
    });
  }

  /* hover/tap hit-test over the placed badge pills: the FIRST badge
     whose rect contains the point becomes the tooltip (full detail) */
  _badgeHover(e) {
    const r = this.cv.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    // "+N more" edge pill: hover/tap unfolds the folded level tags
    const m = this._moreRect;
    this.moreHot = !!m
      && x >= m.x - 6 && x <= m.x + m.w + 6
      && y >= m.y - 8 && y <= m.y + m.h + 8;
    if (!this.badges || !this.badges.length) { this.hoverBadge = null; return; }
    let hit = null;
    for (const b of this.badges) {
      if (x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h) {
        hit = b; break;
      }
    }
    this.hoverBadge = hit;
  }

  /* ── data entry points (kept compatible with the app's call sites) ── */
  setData(bars) { // OHLC-ish bars → close series (+ volume pane)
    const pts = (bars || [])
      .map(b => ({ t: b.time > 1e12 ? b.time / 1000 : b.time, p: b.close, v: b.v || 0 }))
      .filter(p => Number.isFinite(p.t) && p.p > 0);
    this._basePts = pts;
    this._emit();
  }
  tick(p) {
    if (!this._basePts || !this._basePts.length || !(p > 0)) return;
    const now = Date.now() / 1000, last = this._basePts[this._basePts.length - 1];
    if (now - last.t < 1) last.p = p; else this._basePts.push({ t: now, p });
    if (this._basePts.length > 1200) this._basePts.splice(0, this._basePts.length - 1200);
    this._emit();
  }
  setLines(lines) { // [{price, color, title, dash}] — quad-card levels
    this._lines = (lines || []).filter(L => Number.isFinite(L.price))
      .map(L => ({ p: L.price, label: L.title || "", color: L.color || PC_GOLD,
        dash: !!L.dash, contract: !!L.contract }));
    this._emit();
  }
  _emit() {
    if (!this._basePts) return;
    this.setModel({
      series: [{ pts: this._basePts }],
      levels: this._lines,
      ma: this.spark ? 0 : 20,
      t0: this._basePts[0]?.t, t1: this._basePts[this._basePts.length - 1]?.t,
      ariaLabel: this.el?.id ? `${this.el.id} price chart` : "price chart",
    });
  }
  setModel(model) { this.model = model; this.draw(); }

  /* ── the draw ── */
  draw() {
    const m = this.model; if (!m) return;
    const W = this.el.clientWidth || 300, H = this.el.clientHeight || 120;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (this.cv.width !== Math.round(W * dpr) || this.cv.height !== Math.round(H * dpr)) {
      this.cv.width = Math.round(W * dpr); this.cv.height = Math.round(H * dpr);
    }
    const g = this.cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    const ink = getComputedStyle(document.documentElement).getPropertyValue("--ink").trim() || "#e8e8f2";
    const dim = "#cbd5e1";   // minimum muted tone (contrast audit)

    const series = (m.series || [])
      .map(s => ({ ...s, pts: (s.pts || []).filter(p => Number.isFinite(p.t) && Number.isFinite(p.p) && p.p > 0)
                            .sort((a, b) => a.t - b.t) }))
      .filter(s => s.pts.length);
    const main = series[0];
    const spark = this.spark;

    /* ── empty state ── */
    if (!main || main.pts.length < 2) {
      if (!spark) {
        g.fillStyle = dim; g.font = "11px ui-monospace,monospace"; g.textAlign = "center";
        g.fillText(m.emptyText || "waiting for data…", W / 2, H / 2);
        g.textAlign = "left";
      }
      return;
    }

    /* ── layout ── */
    const padL = 4, padR = spark ? 2 : 62, padT = 6, padB = spark ? 2 : 18;
    const plotW = Math.max(20, W - padL - padR), plotH = Math.max(20, H - padT - padB);
    const hasVol = !spark && main.pts.some(p => (p.v || 0) > 0);
    const priceH = hasVol ? plotH * 0.84 : plotH;      // volume sub-pane below
    const volTop = padT + priceH, volH = plotH - priceH;

    /* ── domains ──
       Y = VISIBLE candles (this model's t0..t1 window) + the active
       contract levels (locked Entry/TP/SL) — nothing else scales.
       The fan is NEVER in the domain unclipped: FAN off (domainFan
       "none") contributes ZERO — the fan is never in the domain at
       all; FAN on ("inner") lets the median enter and the q25/q75
       band widen the frame by at most 80% of the data range per
       side (research rule 7: fans get clipped, prices set the range).
       Uninitialized (≤0 / non-finite) quantile points never scale. */
    let lo = Infinity, hi = -Infinity;
    const winT0 = Number.isFinite(m.t0) ? m.t0
      : (main.pts.length ? main.pts[0].t : -Infinity);
    const winT1 = Number.isFinite(m.t1) ? m.t1
      : (main.pts.length ? main.pts[main.pts.length - 1].t : Infinity);
    for (const s of series) for (const p of s.pts) {
      if (p.t < winT0 || p.t > winT1) continue;   // visible window only
      if (!(p.p > 0)) continue;                   // never an uninit zero
      lo = Math.min(lo, p.p);
      hi = Math.max(hi, p.p);
    }
    const levels = (m.levels || []).filter(L => Number.isFinite(L.p));
    /* The locked ENTRY/TP/SL are first-class scale anchors so none can
       disappear beyond an edge; non-contract rungs and LIQ marks remain
       annotations and cannot flatten the price trace. */
    for (const L of levels) if (L.contract) {
      lo = Math.min(lo, L.p);
      hi = Math.max(hi, L.p);
    }
    /* Non-contract levels and a switched-off fan stay outside the
       domain so distant annotations cannot flatten candles. */
    const fanMode = m.domainFan || "none";   // default: price alone (Binance-style)
    if (fanMode !== "none" && m.fan?.pts?.length) {
      const dataLo = lo, dataHi = hi, dRange = Math.max(1e-12, hi - lo);
      for (const f of m.fan.pts) {
        if (Number.isFinite(f.mid) && f.mid > 0) { lo = Math.min(lo, f.mid); hi = Math.max(hi, f.mid); }
        if (fanMode === "inner") for (const k of ["lo2", "hi2"]) if (Number.isFinite(f[k]) && f[k] > 0) {
          // capped: the fan may widen the frame by at most 80% of the
          // data range per side — never enough to flatten the price
          lo = Math.min(lo, Math.max(f[k], dataLo - 0.55 * dRange));
          hi = Math.max(hi, Math.min(f[k], dataHi + 0.55 * dRange));
        }
      }
    }
    const compact = !spark && (plotW < 300 || priceH < 130);
    if (!(hi > lo)) { hi = lo * 1.001 + 1e-9; lo = lo * 0.999; }
    const yStep = pcTickStep(hi - lo, Math.max(2, Math.round(priceH / 52)));
    if (!spark) { lo = Math.floor(lo / yStep) * yStep; hi = Math.ceil(hi / yStep) * yStep; }
    const padY = (hi - lo) * 0.04; lo -= padY; hi += padY;
    const dec = pcDecimals(yStep);

    const allT = main.pts;
    let t0 = m.t0 ?? allT[0].t, t1 = m.t1 ?? allT[allT.length - 1].t;
    if (fanMode !== "none" && m.fan?.pts?.length) t1 = Math.max(t1, m.fan.pts[m.fan.pts.length - 1].t);
    // PA forecast trigger zone lives PAST the last candle — the frame
    // must reach it or the projected box has nowhere to stand.
    if (m.triggerZone && Number.isFinite(Number(m.triggerZone.t1))) {
      t1 = Math.max(t1, Number(m.triggerZone.t1));
    }
    if (!(t1 > t0)) t1 = t0 + 1;

    const X = t => padL + (t - t0) / (t1 - t0) * plotW;
    const Y = p => padT + (hi - p) / (hi - lo) * priceH;

    /* ── downsample to the pixel budget (LTTB) ── */
    const budget = Math.max(24, Math.floor(plotW));
    const drawPts = main.pts.length > budget ? pcLTTB(main.pts, budget) : main.pts;

    /* histogram spark (volume cards): bars from the baseline, no line */
    if (this.histogram) {
      let vmx = 0; for (const p of main.pts) vmx = Math.max(vmx, p.p);
      const bw = Math.max(1, plotW / drawPts.length - 0.5);
      drawPts.forEach((p, i) => {
        const hgt = Math.max(0.5, p.p / (vmx || 1) * (plotH - 2));
        g.fillStyle = (i && p.p < drawPts[i - 1].p) ? "rgba(239,83,80,.55)" : "rgba(38,166,154,.55)";
        g.fillRect(X(p.t) - bw / 2, padT + plotH - hgt, bw, hgt);
      });
      return;
    }

    /* ── price zones: legacy target/stop bands span the plot; PA
       structure zones (OB/FVG) are time-bounded (z.t0/z.t1) and carry
       fillPct — the darker cap shows how far price has traded INTO
       the zone (bull fills down from the top, bear up from the bottom) ── */
    if (!spark && Array.isArray(m.zones) && m.zones.length) {
      const zoneLabels = [];   // placed label rects — two zones that share a top edge
      for (const z of m.zones) {
        const a = Number(z.from), b2 = Number(z.to);
        if (!Number.isFinite(a) || !Number.isFinite(b2)) continue;
        const yA = Y(Math.max(a, Math.min(lo, hi))), yB = Y(Math.min(b2, Math.max(lo, hi)));
        if (!Number.isFinite(yA) || !Number.isFinite(yB)) continue;
        const top = Math.min(yA, yB), hgt = Math.max(2, Math.abs(yB - yA));
        const zx0 = Number.isFinite(Number(z.t0)) ? Math.max(padL, X(Number(z.t0))) : padL;
        const zx1 = Number.isFinite(Number(z.t1)) ? Math.min(padL + plotW, X(Number(z.t1))) : padL + plotW;
        if (zx1 <= zx0) continue;
        g.fillStyle = z.color || "rgba(38,166,154,.08)";
        g.fillRect(zx0, top, zx1 - zx0, hgt);
        const fp = Number(z.fillPct);            // 0..1 (fraction, not %)
        const frac = Number.isFinite(fp) ? Math.min(1, Math.max(0, fp)) : 0;
        if (Number.isFinite(fp) && fp > 0.005) {
          const filled = Math.max(1.5, hgt * frac);
          const fTop = z.bull === false ? (top + hgt - filled) : top;
          g.fillStyle = z.fillColor
            || (z.bull === false ? "rgba(38,166,154,.32)" : "rgba(239,83,80,.32)");
          g.fillRect(zx0, fTop, zx1 - zx0, filled);
        }
        if (z.label) {
          g.font = "bold 9px ui-monospace,monospace";
          // fill % is capped at 100 (never "150%" / negative)
          const txt = z.label + (Number.isFinite(fp) ? ` ${Math.round(frac * 100)}%` : "");
          const tw = g.measureText(txt).width;
          const lx = zx0 + 5;
          // TARGET ZONE and STOP ZONE both start at the entry price: their
          // labels landed on the same pixel row ("ZONEZONE"). Stack them
          // DOWN, staying inside this zone's own box; a label that cannot
          // fit inside its box is dropped (the fill colour still shows it)
          // rather than spilling over a neighbouring zone.
          let ly = top + 11;
          const clash = yy => zoneLabels.some(q =>
            Math.abs(q.y - yy) < 10 && lx < q.x + q.w && lx + tw > q.x);
          while (clash(ly) && ly + 2 <= top + hgt) ly += 10;
          if (!clash(ly) && ly + 2 <= top + hgt && ly <= padT + priceH - 2) {
            zoneLabels.push({ x: lx, y: ly, w: tw });
            g.fillStyle = z.text || "rgba(230,230,245,.75)";
            g.fillText(txt, lx, ly);
          }
          g.font = "11px ui-monospace,monospace";
        }
      }
    }

    /* ── grid + y axis (nice-number ticks) ── */
    if (!spark) {
      g.font = "11px ui-monospace,monospace";
      for (let v = Math.ceil(lo / yStep) * yStep; v <= hi; v += yStep) {
        const y = Y(v);
        g.strokeStyle = "rgba(140,140,170,.11)";
        g.beginPath(); g.moveTo(padL, y); g.lineTo(padL + plotW, y); g.stroke();
        g.fillStyle = dim; g.fillText(pcFmt(v, dec), padL + plotW + 5, y + 3);
      }
      /* ── time axis ── */
      const { ticks } = pcTimeTicks(t0, t1, Math.max(2, Math.floor(plotW / 70)));
      g.fillStyle = dim; g.textAlign = "center";
      for (const t of ticks) g.fillText(pcFmtTime(t, t1 - t0), X(t), H - 5);
      g.textAlign = "left";
    }

    /* ── clip everything data-shaped to the plot ── */
    g.save();
    g.beginPath(); g.rect(padL, padT - 2, plotW, plotH + 4); g.clip();

    /* future region + NOW divider (fact | projection) */
    if (m.nowT != null && m.nowT > t0 && m.nowT < t1) {
      const x = X(m.nowT);
      g.fillStyle = "rgba(130,130,210,.05)";
      g.fillRect(x, padT, padL + plotW - x, plotH);
      g.strokeStyle = "rgba(230,185,61,.5)"; g.setLineDash([3, 3]);
      g.beginPath(); g.moveTo(x, padT); g.lineTo(x, padT + plotH); g.stroke(); g.setLineDash([]);
      if (!spark) {
        // NOW sits in the TOP-LEFT corner of the future region so it never
        // lands on the zone labels (premium/equilibrium/target/stop) or the
        // right-side level tags that share the plot's top edge.
        g.fillStyle = PC_GOLD; g.font = "bold 9px ui-monospace,monospace";
        const nx = Math.min(padL + plotW - 28, x + 5);
        g.fillText("NOW", nx, padT + 9); g.font = "11px ui-monospace,monospace"; }
    }

    /* ── projected future-candle trigger zone (PA forecast): dashed
       box in the future region + live countdown to projection time ── */
    if (m.triggerZone && Number.isFinite(Number(m.triggerZone.t1))
        && Number.isFinite(Number(m.triggerZone.lo))
        && Number.isFinite(Number(m.triggerZone.hi))) {
      const tz = m.triggerZone;
      const xa = X(Number.isFinite(Number(tz.t0)) ? Number(tz.t0) : (m.nowT ?? t0));
      const xb = X(Number(tz.t1));
      const yA = Y(Number(tz.hi)), yB = Y(Number(tz.lo));
      if (xb > xa && Number.isFinite(yA) && Number.isFinite(yB)) {
        const zt = Math.min(yA, yB), zh = Math.max(2, Math.abs(yB - yA));
        g.fillStyle = "rgba(110,126,255,.10)";
        g.fillRect(xa, zt, xb - xa, zh);
        g.strokeStyle = "rgba(110,126,255,.7)";
        g.setLineDash([5, 4]);
        g.strokeRect(xa, zt, xb - xa, zh);
        g.setLineDash([]);
        if (!spark) {
          // t-axis values are epoch SECONDS (server tape) while Date.now()
          // is milliseconds — the old subtraction clamped to a frozen
          // "TRIGGER ZONE · 0m". Normalise to ms so Xm is the real
          // first-passage countdown (2026-12 mandate).
          const t1ms = Number(tz.t1) < 1e12 ? Number(tz.t1) * 1000 : Number(tz.t1);
          const mins = Math.max(0, Math.round((t1ms - Date.now()) / 60000));
          g.fillStyle = "rgba(150,160,255,.95)";
          g.font = "bold 9px ui-monospace,monospace";
          // keep the countdown inside the plot's X extent (it used to run
          // past the right edge on a 390 px canvas and print over the axis)
          const tzt = `TRIGGER ZONE · ${mins}m`;
          const tzw = g.measureText(tzt).width;
          const txx = Math.max(padL + 2, Math.min(xa + 4, padL + plotW - tzw - 2));
          const below = Math.min(zt + zh + 11, padT + priceH - 4);
          // the label sits above the box only when that row is clear of the
          // top edge — otherwise inside the box on its own row
          const above = zt - 4 >= padT + 12;
          g.fillText(tzt, txx, above ? zt - 4 : below);
          g.font = "11px ui-monospace,monospace";
        }
      }
    }

    /* ── fan: nested band clipped to the price-led range; median dashed ── */
    if (m.fan?.pts?.length > 1) {
      const f = m.fan.pts, oT = m.fan.originT ?? f[0].t, oP = m.fan.originP ?? main.pts[main.pts.length - 1].p;
      g.beginPath(); g.moveTo(X(oT), Y(oP));
      f.forEach(p => g.lineTo(X(p.t), Y(p.hi)));
      for (let i = f.length - 1; i >= 0; i--) g.lineTo(X(f[i].t), Y(f[i].lo));
      g.closePath(); g.fillStyle = "rgba(38,166,154,.05)"; g.fill();
      if (f.some(p => Number.isFinite(p.lo2) && Number.isFinite(p.hi2))) {
        // inner band (middle ~50% of outcomes): darker = more likely
        g.beginPath(); g.moveTo(X(oT), Y(oP));
        f.forEach(p => { if (Number.isFinite(p.hi2)) g.lineTo(X(p.t), Y(p.hi2)); });
        for (let i = f.length - 1; i >= 0; i--) if (Number.isFinite(f[i].lo2)) g.lineTo(X(f[i].t), Y(f[i].lo2));
        g.closePath(); g.fillStyle = "rgba(38,166,154,.13)"; g.fill();
      }
      if (f.some(p => Number.isFinite(p.mid))) {
        g.beginPath(); g.moveTo(X(oT), Y(oP));
        f.forEach(p => { if (Number.isFinite(p.mid)) g.lineTo(X(p.t), Y(p.mid)); });
        g.strokeStyle = "#7fd8cf"; g.setLineDash([4, 3]); g.lineWidth = 1.3; g.stroke(); g.setLineDash([]);
      }
      g.lineWidth = 1;
      /* direct band labels at the right edge — the probability chart must
         say WHICH band is which without a legend (Median 50th, Bullish
         upper 75th–90th, Bearish lower 10th–25th) */
      if (!spark && Array.isArray(m.fanLabels)) {
        const last = f[f.length - 1];
        g.font = "bold 9px ui-monospace,monospace";
        g.textAlign = "right";
        // Phase-5 A: the five percentile lines are named by their own
        // percentile; a label that would sit within 11 px of one already
        // drawn is skipped (de-collide), never printed on top of another.
        const placed = [];
        const put = (val, label, color, yIf) => {
          if (!Number.isFinite(val)) return;
          const y = Number.isFinite(yIf) ? yIf : Y(val);
          if (y < padT + 6 || y > padT + priceH - 2) return;
          if (placed.some(py => Math.abs(py - y) < 11)) return;
          placed.push(y);
          g.fillStyle = color;
          g.fillText(label, padL + plotW - 3, y - 2);
        };
        put(last.hi, "90th", "rgba(95,200,160,.95)");
        put(last.hi2 ?? last.hi, "75th", "rgba(95,200,160,.95)");
        put(last.mid, "50th", "#7fd8cf");
        put(last.lo2 ?? last.lo, "25th", "rgba(240,90,110,.95)");
        put(last.lo, "10th", "rgba(240,90,110,.95)");
        g.textAlign = "left";
        g.font = "11px ui-monospace,monospace";
      }
    }

    /* ── volume sub-pane (own scale; never touches the price range) ── */
    if (hasVol) {
      let vmax = 0; for (const p of main.pts) vmax = Math.max(vmax, p.v || 0);
      const bw = Math.min(12, Math.max(1, plotW / drawPts.length - 0.5));
      drawPts.forEach((p, i) => {
        const hgt = Math.max(0.5, (p.v || 0) / (vmax || 1) * (volH - 6));
        g.fillStyle = (i && p.p < drawPts[i - 1].p) ? "rgba(239,83,80,.5)" : "rgba(38,166,154,.5)";
        g.fillRect(X(p.t) - bw / 2, volTop + volH - hgt, bw, hgt);
      });
      g.fillStyle = dim; g.font = "8px ui-monospace,monospace";
      g.fillText("VOL " + pcFmtVol(vmax), padL + 1, volTop + 8);
      g.font = "11px ui-monospace,monospace";
    }

    /* ── levels: in-range = line + direct tag; off-scale = edge tag ── */
    const offScale = [];
    const levelYs = levels.map(L => ({ L, y: (L.p >= lo && L.p <= hi) ? Y(L.p) : null }));
    const crowded = L => levelYs.some(o => o.L !== L && o.y != null &&
      Math.abs(o.y - Y(L.p)) < 14);
    // Right-edge tags: spread vertically so no two tags overlap (TP2/TP2,
    // TP/TF60m, ZONE ▲ on a phone canvas used to print on top of each
    // other). Each tag keeps >= 12 px from the previous one; the sorted
    // stack is pushed down, then pulled back inside the plot.
    const inRange = levels.filter(L => L.p >= lo && L.p <= hi);
    const tagY = new Map();
    {
      const ord = inRange.slice().sort((a, b) => Y(a.p) - Y(b.p));
      let prev = -Infinity;
      for (const L of ord) {
        const y = Math.max(Y(L.p), prev + 12);
        tagY.set(L, y); prev = y;
      }
      const over = prev - (padT + priceH - 4);
      if (over > 0) for (const L of ord.slice().reverse()) {
        const y = Math.min(tagY.get(L), (ord[ord.indexOf(L) + 1]
          ? tagY.get(ord[ord.indexOf(L) + 1]) - 12 : padT + priceH - 4));
        tagY.set(L, y);
      }
    }
    const narrow = (W || 0) < 380;
    // ── bbox collision manager (2026-12 mandate): the right edge shows
    //    at most 3 level tags — contract levels first, then proximity to
    //    the last price. The rest fold into a "+N more" pill that the
    //    hover/tap machinery unfolds (this.moreHot). ──
    const MAX_EDGE_TAGS = 3;
    const _lastP = main.pts[main.pts.length - 1].p;
    const _edgeAll = levels
      .filter(L => L.p >= lo && L.p <= hi && !spark && L.label);
    _edgeAll.sort((a, b) => (a.contract ? 0 : 1) - (b.contract ? 0 : 1)
      || Math.abs(a.p - _lastP) - Math.abs(b.p - _lastP));
    const _edgeN = Math.max(0, _edgeAll.length - MAX_EDGE_TAGS);
    const _edgeOpen = _edgeN > 0 && !!this.moreHot;
    const _edgeShow = (_edgeN > 0 && !_edgeOpen)
      ? new Set(_edgeAll.slice(0, MAX_EDGE_TAGS)) : new Set(_edgeAll);
    // right-edge level-tag rows are recorded so overlay labels drawn later
    // can step around them ("PROPULSION · pend 0%" used to end under the
    // axis pill at the same height and print across it)
    const tagRows = [];
    for (const L of levels) {
      if (L.p < lo || L.p > hi) { offScale.push(L); continue; }
      const y = Y(L.p);
      g.strokeStyle = L.color; g.globalAlpha = .85;
      g.setLineDash(L.dash ? [6, 4] : []);
      g.beginPath(); g.moveTo(padL, y); g.lineTo(padL + plotW, y); g.stroke();
      g.setLineDash([]); g.globalAlpha = 1;
      if (!spark && L.label && _edgeShow.has(L)) {
        const ty = tagY.get(L) ?? y;
        tagRows.push({ y: ty, x: padL + plotW });
        g.font = "bold 9px ui-monospace,monospace";
        g.fillStyle = L.color; g.globalAlpha = .9;
        g.fillRect(padL + plotW + 1, ty - 8, padR - 3, 15);
        g.globalAlpha = 1;
        g.fillStyle = "#0b0b14";
        // fit the tag to the 56 px axis strip — long names (EQUILIBRIUM,
        // PREMIUM, 7D H) used to bleed over the neighbouring tag
        g.fillText(pcFitText(g, L.label, padR - 7), padL + plotW + 4, ty + 3);
        // left-side "LABEL price" repeats the right tag; on phone-width
        // canvases keep only the right tag so the two never collide
        if (!compact && !narrow && !crowded(L)) { g.fillStyle = L.color; g.fillText(`${L.label} ${pcFmt(L.p, dec)}`, padL + 4, y - 3); }
        g.font = "11px ui-monospace,monospace";
      }
    }
    // "+N more" pill — the honest summary of folded tags, tappable/hoverable
    this._moreRect = null;
    if (_edgeN > 0 && !_edgeOpen) {
      const shownYs = [..._edgeShow].map(L => tagY.get(L) ?? Y(L.p));
      const yBase = Math.min(padT + priceH - 12,
        (shownYs.length ? Math.max(...shownYs) : padT + 12) + 14);
      g.font = "bold 9px ui-monospace,monospace";
      const t = `+${_edgeN} more`;
      const tw = Math.min(padR - 3, g.measureText(t).width + 10);
      const tx = padL + plotW + 1;
      g.fillStyle = "rgba(30,41,59,.95)";
      g.fillRect(tx, yBase - 8, tw, 15);
      g.fillStyle = "#e2e8f0";
      g.fillText(t, tx + 4, yBase + 3);
      g.font = "11px ui-monospace,monospace";
      this._moreRect = { x: tx, y: yBase - 8, w: tw, h: 15 };
    }

    /* ── series: subtle area, then the hero stroke; gaps break the path ── */
    const seriesColor = main.color || (main.pts[main.pts.length - 1].p >= main.pts[0].p ? PC_UP : PC_DN);
    const medianDt = (() => {
      if (main.pts.length < 3) return 0;
      const dts = [];
      for (let i = 1; i < main.pts.length; i++) dts.push(main.pts[i].t - main.pts[i - 1].t);
      return dts.sort((a, b) => a - b)[Math.floor(dts.length / 2)] || 0;
    })();
    const trace = (pts, closeArea) => {
      g.beginPath();
      let pen = false, prevT = null;
      pts.forEach(p => {
        const x = X(p.t), y = Y(p.p);
        if (!pen || (medianDt && prevT != null && p.t - prevT > 3 * medianDt)) {
          if (closeArea && pen) { /* area closes per-segment below */ }
          g.moveTo(x, y); pen = true;
        } else g.lineTo(x, y);
        prevT = p.t;
      });
    };
    if (!spark) { // area fill (segment-wise so gaps stay honest)
      const grad = g.createLinearGradient(0, padT, 0, padT + priceH);
      const base = seriesColor === PC_UP ? "38,166,154" : seriesColor === PC_DN ? "239,83,80" : "226,226,245";
      grad.addColorStop(0, `rgba(${base},.20)`); grad.addColorStop(1, `rgba(${base},0)`);
      g.beginPath();
      let pen = false, prevT = null, segStart = null;
      drawPts.forEach(p => {
        const x = X(p.t), y = Y(p.p);
        if (!pen || (medianDt && prevT != null && p.t - prevT > 3 * medianDt)) {
          if (pen && segStart) { g.lineTo(X(prevT), padT + priceH); g.lineTo(X(segStart), padT + priceH); g.closePath(); }
          g.moveTo(x, y); pen = true; segStart = p.t;
        } else g.lineTo(x, y);
        prevT = p.t;
      });
      if (pen && segStart) { g.lineTo(X(prevT), padT + priceH); g.lineTo(X(segStart), padT + priceH); g.closePath(); }
      g.fillStyle = grad; g.fill();
    }
    trace(drawPts, false);
    g.strokeStyle = seriesColor; g.lineWidth = spark ? 1.5 : 2;
    g.lineJoin = "round"; g.lineCap = "round"; g.stroke(); g.lineWidth = 1;

    /* ── moving-average overlay (muted, thinner, end-labelled) ── */
    const maN = m.ma | 0;
    if (!spark && maN >= 2 && main.pts.length >= maN) {
      let acc = 0; const maPts = [];
      main.pts.forEach((p, i) => {
        acc += p.p; if (i >= maN) acc -= main.pts[i - maN].p;
        if (i >= maN - 1) maPts.push({ t: p.t, p: acc / maN });
      });
      g.beginPath();
      maPts.forEach((p, i) => i ? g.lineTo(X(p.t), Y(p.p)) : g.moveTo(X(p.t), Y(p.p)));
      g.strokeStyle = "rgba(235,235,250,.55)"; g.lineWidth = 1; g.stroke();
      const lp2 = maPts[maPts.length - 1];
      if (!compact && Math.abs(Y(lp2.p) - Y(main.pts[main.pts.length - 1].p)) > 13) {
        g.fillStyle = "rgba(235,235,250,.75)"; g.font = "8px ui-monospace,monospace";
        g.fillText("MA" + maN, Math.max(padL + 2, X(lp2.t) - 30), Y(lp2.p) - 3);
        g.font = "11px ui-monospace,monospace";
      }
    }

    /* ── overlays passed in by the caller (already computed series);
       ov.mark = point markers instead of a line (liquidity sweeps) ──
       Part 2: badges are collected first, then placed by
       pcStaggerBadges (2D Y/X) so no two label pills overlap. */
    const badgeCand = [];
    for (const ov of (m.overlays || [])) {
      if (!ov.pts?.length) continue;
      if (ov.mark) {
        g.fillStyle = ov.color || "#e8e8f2";
        for (const p of ov.pts) {
          g.beginPath(); g.arc(X(p.t), Y(p.p), 3.2, 0, 7); g.fill();
          g.globalAlpha = .55;
          g.beginPath(); g.arc(X(p.t), Y(p.p), 6.5, 0, 7); g.stroke();
          g.globalAlpha = 1;
        }
        if (ov.label && !spark) {
          const e = ov.pts[ov.pts.length - 1];
          g.font = "bold 8px ui-monospace,monospace";
          // the badge text is SHORTENED to the pill width (measured with
          // the real font) — the old min(150, width+12) clamp let a long
          // pattern name overflow its own pill and the pill overflow the
          // plot: "MITIGATION · pend 4…" printed right across the axis
          const lbl = pcFitText(g, ov.label, 120);
          const tw = Math.min(134, Math.max(30, g.measureText(lbl).width + 12));
          badgeCand.push({
            x: Math.min(padL + plotW - tw - 2, X(e.t) + 8),
            y: Y(e.p) - 18, w: tw, h: 14, ov, label: lbl,
          });
          g.font = "11px ui-monospace,monospace";
        }
        continue;
      }
      g.beginPath();
      ov.pts.forEach((p, i) => i ? g.lineTo(X(p.t), Y(p.p)) : g.moveTo(X(p.t), Y(p.p)));
      g.strokeStyle = ov.color || "rgba(235,235,250,.55)";
      g.setLineDash(ov.dash ? [4, 3] : []); g.stroke(); g.setLineDash([]);
      if (ov.label && !spark) {
        const e = ov.pts[ov.pts.length - 1];
        g.fillStyle = ov.color || "#e8e8f2"; g.font = "8px ui-monospace,monospace";
        // trendline / overlay names are long ("rising support trendline");
        // cap them to 16 chars and keep the right edge inside the plot —
        // they used to start on the candles and run past the axis into the
        // price tags
        const lbl = pcFitText(g, ov.label, Math.min(150, plotW - 10));
        const lw = g.measureText(lbl).width;
        const ly0 = Y(e.p) - 3;
        const lxx = Math.max(padL + 2, Math.min(X(e.t) + 3, padL + plotW - lw - 2));
        // drop this label when it would sit on a right-edge level tag
        if (!tagRows.some(r => ly0 > r.y - 8 && ly0 - 8 < r.y + 7 && lxx + lw > r.x - 4)) {
          g.fillText(lbl, lxx, ly0);
        }
        g.font = "11px ui-monospace,monospace";
      }
    }

    /* ── Part 2: place the badges (no two label pills may overlap),
       draw pill backgrounds + labels, keep hitboxes for hover/tap
       detail. Dropped placements (placed:false) are simply not
       drawn — the dots below them still mark the event. ── */
    this.badges = [];
    if (!spark && badgeCand.length) {
      const box = { x0: padL + 2, y0: padT + 2,
                    x1: padL + plotW - 2, y1: padT + priceH - 2 };
      const spots = pcStaggerBadges(badgeCand, box);
      g.font = "bold 8px ui-monospace,monospace";
      for (let i = 0; i < badgeCand.length; i++) {
        const it = badgeCand[i], sp = spots[i];
        if (!sp || !sp.placed) continue;
        const ov = it.ov;
        pcRoundRect(g, sp.x, sp.y, sp.w, sp.h, 6);
        g.fillStyle = "rgba(12,15,28,.86)";
        g.fill();
        g.strokeStyle = ov.color || "rgba(232,232,242,.4)";
        g.lineWidth = 1; g.stroke(); g.lineWidth = 1;
        g.fillStyle = ov.color || "#e8e8f2";
        const _btxt = it.label || pcFitText(g, ov.label, sp.w - 12);
        g.fillText(_btxt, sp.x + 6, sp.y + 10);
        this.badges.push({ x: sp.x, y: sp.y, w: sp.w, h: sp.h,
                           label: _btxt,
                           detail: ov.detail || ov.label,
                           color: ov.color || "#e8e8f2" });
      }
      /* full detail on hover/tap — the badge under the pointer opens
         a wrapped tooltip with the event's verbatim detail line */
      const hb = this.hoverBadge && this.badges.find(
        b => b.label === this.hoverBadge.label
             && b.x === this.hoverBadge.x && b.y === this.hoverBadge.y);
      if (hb) {
        const text = String(hb.detail || hb.label);
        g.font = "9px ui-monospace,monospace";
        const maxW = Math.min(230, box.x1 - box.x0 - 8);
        const words = text.split(/\s+/);
        const lines = []; let cur = "";
        for (const w of words) {
          const t = cur ? cur + " " + w : w;
          if (g.measureText(t).width > maxW - 12 && cur) {
            lines.push(cur); cur = w;
          } else cur = t;
        }
        if (cur) lines.push(cur);
        const use = lines.slice(0, 4);
        const tw = Math.min(maxW, Math.max(
          ...use.map(l => g.measureText(l).width)) + 12);
        const th = use.length * 11 + 8;
        let tx = Math.min(Math.max(hb.x, box.x0), box.x1 - tw);
        let ty = hb.y + hb.h + 4;
        if (ty + th > box.y1) ty = hb.y - th - 4;
        pcRoundRect(g, tx, ty, tw, th, 5);
        g.fillStyle = "rgba(8,10,20,.96)"; g.fill();
        g.strokeStyle = hb.color; g.lineWidth = 1; g.stroke();
        g.fillStyle = "#e8e8f2";
        use.forEach((ln, i) => g.fillText(ln, tx + 6, ty + 13 + i * 11));
        g.font = "11px ui-monospace,monospace";
      } else {
        g.font = "11px ui-monospace,monospace";
      }
    }

    /* ── last point: dot + dashed last-price line + axis tag ── */
    const lp = main.pts[main.pts.length - 1], lx = X(lp.t), ly = Y(lp.p);
    g.fillStyle = seriesColor; g.beginPath(); g.arc(lx, ly, spark ? 2 : 3, 0, 7); g.fill();
    if (!spark) {
      g.strokeStyle = seriesColor; g.globalAlpha = .5; g.setLineDash([4, 4]);
      g.beginPath(); g.moveTo(padL, ly); g.lineTo(padL + plotW, ly); g.stroke();
      g.setLineDash([]); g.globalAlpha = 1;
    }
    g.restore(); // un-clip for axis tags

    if (!spark) {
      // off-scale levels: pinned to the plot edge they lie beyond,
      // with their real distance from the last price (never hidden,
      // never allowed to compress the data range). Several pinned levels
      // share ONE edge row, so their left-side text used to print on top
      // of itself ("PREMIUM ▲ +X% 7D H ▲ …") — the detail line goes on
      // its own row per level, capped at the plot width.
      let offRow = 0, offRowDn = 0;
      for (const L of offScale) {
        const above = L.p > hi, ey = above ? padT + 8 : padT + priceH - 8;
        g.fillStyle = L.color;
        g.beginPath();
        if (above) { g.moveTo(padL + plotW - 5, ey + 3); g.lineTo(padL + plotW + 5, ey + 3); g.lineTo(padL + plotW, ey - 3); }
        else { g.moveTo(padL + plotW - 5, ey - 3); g.lineTo(padL + plotW + 5, ey - 3); g.lineTo(padL + plotW, ey + 3); }
        g.closePath(); g.fill();
        if (compact) continue;   // small cards: arrow only — TP/SL values live in the card text
        g.fillRect(padL + plotW + 1, ey - 8, padR - 2, 15);
        g.fillStyle = "#0b0b14"; g.font = "bold 9px ui-monospace,monospace";
        g.fillText(pcFitText(g, L.label || "", padR - 7), padL + plotW + 4, ey + 3);
        if (L.label) {
          const dist = lp.p ? (L.p / lp.p - 1) * 100 : 0;
          g.fillStyle = L.color; g.font = "8px ui-monospace,monospace"; g.textAlign = "right";
          const i = above ? offRow++ : offRowDn++;
          const ry = above ? padT + 26 + i * 10 : padT + priceH - 26 - i * 10;
          g.fillText(`${L.label} ${pcFmt(L.p, dec)} ${above ? "▲" : "▼"} ${dist >= 0 ? "+" : ""}${dist.toFixed(2)}%`,
                     padL + plotW - 6, Math.max(padT + 8, Math.min(padT + priceH - 4, ry)));
          g.textAlign = "left";
        }
        g.font = "11px ui-monospace,monospace";
      }
      g.fillStyle = seriesColor;
      g.fillRect(padL + plotW + 1, ly - 9, padR - 2, 18);
      g.fillStyle = "#0b0b14"; g.font = "bold 10px ui-monospace,monospace";
      g.fillText(pcFmt(lp.p, dec), padL + plotW + 4, ly + 3.5);
      /* H/L direct labels (selective annotation of extremes) */
      let hp = main.pts[0], lpLow = main.pts[0];
      for (const p of main.pts) { if (p.p > hp.p) hp = p; if (p.p < lpLow.p) lpLow = p; }
      g.fillStyle = dim; g.font = "8px ui-monospace,monospace";
      if (!compact && hp !== lp && hp.t !== lpLow.t) {
        const nearLast = p => Math.abs(X(p.t) - lx) < 46 && Math.abs(Y(p.p) - ly) < 16;
        if (!nearLast(hp))
          g.fillText("H " + pcFmt(hp.p, dec), Math.min(padL + plotW - 52, Math.max(padL, X(hp.t) - 8)), Math.max(8, Y(hp.p) - 4));
        if (!nearLast(lpLow) && Math.abs(Y(lpLow.p) - Y(hp.p)) > 12)
          g.fillText("L " + pcFmt(lpLow.p, dec), Math.min(padL + plotW - 52, Math.max(padL, X(lpLow.t) - 8)), Math.min(padT + priceH - 12, Y(lpLow.p) + 10));
      }
      g.font = "11px ui-monospace,monospace";
    }

    /* ── crosshair: magnet-snapped to the nearest real point ── */
    if (this.cross && !spark) {
      const { x, y } = this.cross;
      if (x >= padL && x <= padL + plotW && y >= padT && y <= padT + plotH) {
        const tAt = t0 + (x - padL) / plotW * (t1 - t0);
        let near = main.pts[0];
        for (const p of main.pts) if (Math.abs(p.t - tAt) < Math.abs(near.t - tAt)) near = p;
        const nx = X(near.t), ny = Y(near.p);
        g.strokeStyle = "rgba(210,210,240,.4)"; g.setLineDash([3, 3]);
        g.beginPath(); g.moveTo(nx, padT); g.lineTo(nx, padT + plotH);
        g.moveTo(padL, ny); g.lineTo(padL + plotW, ny); g.stroke(); g.setLineDash([]);
        g.fillStyle = "#fff"; g.beginPath(); g.arc(nx, ny, 3.2, 0, 7); g.fill();
        g.fillStyle = "#26263a"; g.fillRect(padL + plotW + 1, ny - 8, padR - 2, 16);
        g.fillStyle = "#fff"; g.font = "bold 9px ui-monospace,monospace";
        g.fillText(pcFmt(near.p, dec), padL + plotW + 4, ny + 3);
        const first = main.pts[0];
        const chg = first?.p ? (near.p / first.p - 1) * 100 : 0;
        const txt = `${pcFmtTime(near.t, t1 - t0)}${t1 - t0 < 240 ? "" : ""} · ${pcFmt(near.p, dec)} · ${chg >= 0 ? "+" : ""}${chg.toFixed(2)}%` +
                    ((near.v || 0) > 0 ? ` · Vol ${pcFmtVol(near.v)}` : "");
        g.font = "9px ui-monospace,monospace";
        const tw = g.measureText(txt).width + 10;
        const bx = Math.min(Math.max(nx + 8, padL), padL + plotW - tw), by = Math.max(padT + 2, ny - 30);
        g.fillStyle = "rgba(16,16,28,.92)"; g.fillRect(bx, by, tw, 16);
        g.strokeStyle = "rgba(160,160,200,.35)"; g.strokeRect(bx, by, tw, 16);
        g.fillStyle = ink; g.fillText(txt, bx + 5, by + 11.5);
      }
    }

    /* ── ARIA summary (canvas is role=img; keep its label truthful) ── */
    const label = m.ariaLabel || "line chart";
    const first = main.pts[0];
    this.cv.setAttribute("aria-label",
      `${label}. Last ${pcFmt(lp.p, dec)} at ${pcFmtTime(lp.t, t1 - t0)}, ` +
      `range ${pcFmt(lo + padY, dec)} to ${pcFmt(hi - padY, dec)}, ` +
      `${main.pts.length} points from ${pcFmt(first.p, dec)}.`);
  }
}

/* global (loaded as a classic script before the app module) */
/* ── SIGN INVARIANT (user order 2026-12) ──────────────────────────────
   A published ladder must match its stated side:
     BUY  (+1): SL < Entry < TP        SELL (−1): TP < Entry < SL
   Charts are publication surfaces: a wrong-side pair must never be
   drawn.  Returns {ok, why}; with no signed side there is nothing to
   judge (ok).  The server re-aligns the contract; this is the client
   assertion that catches any path that still mixes a SELL headline
   with a BUY ladder. */
window.assertLadderSide = function (side, entry, tp, sl) {
  const s = Number(side);
  if (s !== 1 && s !== -1) return { ok: true, why: "" };
  const e = Number(entry), t = Number(tp), l = Number(sl);
  if (![e, t, l].every(Number.isFinite))
    return { ok: false, why: "missing entry/TP/SL" };
  const ok = s === 1 ? (t > e && e > l) : (t < e && e < l);
  return { ok, why: ok ? "" :
    (s === 1 ? `BUY ladder inverted (TP ${t} entry ${e} SL ${l})`
             : `SELL ladder inverted (TP ${t} entry ${e} SL ${l})`) };
};

window.PriceChart = PriceChart;
/* pure helper exported for the node collision tests (and debugging) */
window.pcStaggerBadges = pcStaggerBadges;
if (typeof module !== "undefined" && module.exports) {
  module.exports = { pcStaggerBadges, pcRoundRect, PriceChart };
}
