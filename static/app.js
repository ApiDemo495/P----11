"use strict";

const ASSETS = ["BTC", "ETH", "SOL", "BNB", "PAXG"];
const state = { asset: "BTC", tab: "signals", quotes: {} };

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, d = 2) => (v == null || Number.isNaN(Number(v)) ? "n/a" : Number(v).toFixed(d));
const fmtDate = (ms) => (ms ? new Date(Number(ms)).toISOString().slice(0, 10) : "—");
const clsSign = (v) => (v == null ? "" : Number(v) > 0 ? "pos" : Number(v) < 0 ? "neg" : "");

async function api(url, opts) {
  const r = await fetch(url, opts);
  return r.json();
}

function buildAssetBar() {
  const bar = $("asset-bar");
  bar.innerHTML = ASSETS.map((a) => {
    const q = state.quotes[a];
    const px = q ? ` $${Number(q.price).toLocaleString(undefined, { maximumFractionDigits: q.price < 10 ? 3 : 1 })}` : "";
    return `<button class="asset-btn ${a === state.asset ? "active" : ""}" data-asset="${a}">${a}${px}</button>`;
  }).join("");
  bar.querySelectorAll(".asset-btn").forEach((btn) => {
    btn.onclick = () => {
      state.asset = btn.dataset.asset;
      buildAssetBar();
      refreshAll();
    };
  });
}

function drawChart(bars) {
  const canvas = $("price-canvas");
  if (!canvas || !bars || bars.length < 2) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width = canvas.clientWidth || 340;
  const h = canvas.height = 140;
  ctx.clearRect(0, 0, w, h);
  const closes = bars.map((b) => Number(b.c));
  const mn = Math.min(...closes);
  const mx = Math.max(...closes);
  const span = Math.max(mx - mn, 1e-9);
  ctx.strokeStyle = closes[closes.length - 1] >= closes[0] ? "#22c55e" : "#ef4444";
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  closes.forEach((v, i) => {
    const x = (i / (closes.length - 1)) * (w - 16) + 8;
    const y = h - 14 - ((v - mn) / span) * (h - 28);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = "#8b9bb0";
  ctx.font = "11px system-ui";
  ctx.fillText(mx.toFixed(mx < 10 ? 3 : 1), 8, 12);
  ctx.fillText(mn.toFixed(mn < 10 ? 3 : 1), 8, h - 4);
}

async function loadSignals() {
  const [qs, bars] = await Promise.all([
    api(`/api/quant/status?asset=${encodeURIComponent(state.asset)}`),
    api(`/api/data/bars?symbol=${encodeURIComponent(state.asset)}&interval=1h&limit=120`),
  ]);
  const snap = qs.live_feature_snapshot || {};
  const ev = qs.eval || {};
  const rows = (ev.results || []).filter((r) => r.asset === state.asset);
  const promoted = rows.filter((r) => r.promoted);
  $("sig-title").textContent = `${state.asset} · Quant Core (${snap.n_spot_1h || 0} 1h bars)`;
  const pb = $("promo-badge");
  pb.textContent = promoted.length ? `PROMOTED (${promoted.length})` : "BLOCKED";
  pb.className = `badge ${promoted.length ? "promoted" : "blocked"}`;
  const best = rows.slice().sort((a, b) => (b.maker_stressed_net_bp ?? -999) - (a.maker_stressed_net_bp ?? -999))[0] || {};
  $("sig-summary").innerHTML = [
    ["Last Close", snap.last_close != null ? `$${snap.last_close}` : "n/a"],
    ["Best H / Model", best.horizon_h ? `${best.horizon_h}h · ${best.model}` : "n/a"],
    ["OOF Stressed bp", best.maker_stressed_net_bp != null ? `${fmt(best.maker_stressed_net_bp)} bp` : "n/a"],
    ["OOF Brier / DSR", best.brier != null ? `${fmt(best.brier, 4)} / ${fmt(best.maker_dsr, 3)}` : "n/a"],
  ].map(([k, v]) => `<div class="kv"><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join("");
  const feats = snap.features || {};
  const cov = snap.coverage || {};
  $("feat-grid").innerHTML = Object.keys(feats).map((k) => {
    const v = feats[k];
    const c = cov[k] != null ? `${Math.round(cov[k] * 100)}% cov` : "";
    return `<div class="feat"><span>${esc(k)} · ${esc(c)}</span><b>${v == null ? "n/a" : fmt(v, 3)}</b></div>`;
  }).join("");
  const sz = qs.sizing || {};
  $("sizing-note").textContent = `Sizing ($${sz.equity_usdt ?? 10}): ${sz.note || "auto-trade disabled for blocked cells"}`;
  if (bars && bars.ok) drawChart(bars.bars);
}

async function loadBacktest() {
  const qs = await api(`/api/quant/status?asset=${encodeURIComponent(state.asset)}`);
  const ev = qs.eval || {};
  const rows = ev.results || [];
  $("bt-meta").textContent = ev.generated_utc
    ? `Generated ${ev.generated_utc} · Trials ${ev.n_trials} · Promoted ${ev.promoted_count ?? 0}/${rows.length} · ${ev.note || ""}`
    : "No evaluation generated yet. Click Run Eval.";
  $("bt-table").querySelector("tbody").innerHTML = rows.map((r) => `
    <tr>
      <td>${esc(r.asset)}</td>
      <td>${esc(r.horizon_h)}h</td>
      <td>${esc(r.model)}</td>
      <td>${esc(r.maker_n ?? r.taker_n ?? 0)}</td>
      <td>${fmt(r.brier, 4)}</td>
      <td class="${clsSign(r.taker_net_bp)}">${fmt(r.taker_net_bp)}</td>
      <td class="${clsSign(r.maker_net_bp)}">${fmt(r.maker_net_bp)}</td>
      <td class="${clsSign(r.maker_stressed_net_bp)}">${fmt(r.maker_stressed_net_bp)}</td>
      <td class="${clsSign(r.funding_bp)}">${fmt(r.funding_bp)}</td>
      <td>${fmt(r.maker_dsr, 3)}</td>
      <td>${esc(r.positive_years_count ?? 0)}/${esc(r.years_count ?? 0)}</td>
      <td><span class="badge ${r.promoted ? "promoted" : "blocked"}">${r.promoted ? "PROMOTED" : "BLOCKED"}</span></td>
    </tr>`).join("") || `<tr><td colspan="12" style="text-align:center;color:#8b9bb0">No rows</td></tr>`;
}

async function loadPaper() {
  const st = await api("/api/paper/status");
  $("pb-summary").innerHTML = [
    ["Equity", `$${fmt(st.equity_usdt)}`],
    ["Cash", `$${fmt(st.cash_usdt)}`],
    ["Realized", `$${fmt(st.realized_usdt, 4)}`],
    ["Fees Paid", `$${fmt(st.fees_paid_usdt, 4)}`],
    ["Open / Closed", `${st.open_count ?? 0} / ${st.closed_count ?? 0}`],
  ].map(([k, v]) => `<div class="kv"><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join("");
  const w = $("pb-warn");
  if (st.min_notional_warning) {
    w.style.display = "block";
    w.textContent = st.min_notional_warning;
  } else {
    w.style.display = "none";
  }
  $("pb-open").querySelector("tbody").innerHTML = (st.open || []).map((p) => `
    <tr>
      <td>${esc(p.id.slice(0, 8))}</td><td>${esc(p.symbol)}</td><td>${esc(p.side)}</td>
      <td>${fmt(p.entry)}</td><td>${fmt(p.tp)}</td><td>${fmt(p.sl)}</td><td>$${fmt(p.notional)}</td>
      <td><button class="btn sm" data-close="${esc(p.id)}" data-px="${esc(p.mark_price || p.entry)}">Close</button></td>
    </tr>`).join("") || `<tr><td colspan="8" style="text-align:center;color:#8b9bb0">No open positions</td></tr>`;
  $("pb-open").querySelectorAll("[data-close]").forEach((btn) => {
    btn.onclick = async () => {
      await api("/api/paper/close", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pos_id: btn.dataset.close, exit_price: Number(btn.dataset.px) }),
      });
      loadPaper();
    };
  });
  $("pb-closed").querySelector("tbody").innerHTML = (st.closed || []).map((p) => `
    <tr>
      <td>${esc(p.symbol)}</td><td>${esc(p.side)}</td><td>${esc(p.exit_reason)}</td>
      <td>${fmt(p.exit_price)}</td>
      <td class="${clsSign(p.pnl_usdt)}">$${fmt(p.pnl_usdt, 4)}</td>
      <td class="${clsSign(p.pnl_bps)}">${fmt(p.pnl_bps)}</td>
    </tr>`).join("") || `<tr><td colspan="6" style="text-align:center;color:#8b9bb0">No closed positions</td></tr>`;
}

async function loadHealth() {
  const [hl, ds] = await Promise.all([api("/api/health"), api("/api/data/status")]);
  const f = hl.feed || {};
  state.quotes = f.quotes || {};
  const pill = $("feed-pill");
  pill.textContent = f.active_venue ? `${f.data_mode} · ${f.active_venue}` : (f.data_mode || "OFFLINE");
  pill.className = `feed-pill ${f.data_mode === "LIVE_REST" ? "live" : ""}`;
  buildAssetBar();
  const lk = ds.lake || {};
  $("hl-summary").innerHTML = [
    ["Commit", hl.commit || "—"],
    ["Uptime", `${Math.round(hl.uptime_s || 0)}s`],
    ["Lake Size", `${lk.size_mb ?? 0} MB`],
    ["Feed Mode", f.data_mode || "OFFLINE"],
    ["Eval Running", hl.eval?.running ? "YES" : "NO"],
  ].map(([k, v]) => `<div class="kv"><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join("");
  const rows = [];
  for (const t of ["bars", "funding", "metrics_daily"]) {
    for (const r of (lk.tables && lk.tables[t]) || []) {
      rows.push(`<tr><td>${t}</td><td>${esc(r.symbol)}</td><td>${esc(r.market ? `${r.market}/${r.interval}` : "—")}</td><td>${r.count}</td><td>${fmtDate(r.min_ms)}</td><td>${fmtDate(r.max_ms)}</td></tr>`);
    }
  }
  $("hl-table").querySelector("tbody").innerHTML = rows.join("") || `<tr><td colspan="6" style="text-align:center;color:#8b9bb0">No lake data</td></tr>`;
}

async function refreshAll() {
  await loadHealth();
  if (state.tab === "signals") await loadSignals();
  else if (state.tab === "backtest") await loadBacktest();
  else if (state.tab === "paper") await loadPaper();
}

function bindEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.onclick = () => {
      state.tab = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${state.tab}`));
      refreshAll();
    };
  });
  $("btn-eval").onclick = async () => {
    $("btn-eval").disabled = true;
    await api("/api/quant/eval", { method: "POST" });
    setTimeout(() => { $("btn-eval").disabled = false; loadBacktest(); }, 3000);
  };
  $("pb-form").onsubmit = async (e) => {
    e.preventDefault();
    const body = {
      symbol: state.asset,
      tf: "tf4",
      side: $("pb-side").value,
      entry: Number($("pb-entry").value),
      tp: Number($("pb-tp").value),
      sl: Number($("pb-sl").value),
    };
    const n = $("pb-notional").value;
    if (n) body.notional = Number(n);
    const res = await api("/api/paper/open", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) alert(res.error || "Failed to open position");
    loadPaper();
  };
}

bindEvents();
refreshAll();
setInterval(() => { if (!document.hidden) refreshAll().catch(() => {}); }, 20000);
