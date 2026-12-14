"use strict";

const SERIES_COLORS = {
  "TRTM": "#38bdf8",
  "LW-Qn": "#f59e0b",
  "RTM-CWH": "#a78bfa",
  "GMV-Tyler": "#34d399",
  "MRCD": "#fb923c",
  "R-NL": "#e879f9",
  "1/N": "#64748b",
};

const DEFAULT_VISIBLE = new Set(["TRTM", "LW-Qn", "MRCD", "R-NL", "1/N"]);

function setupCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: rect.width, h: rect.height };
}

function renderRollingChart(rolling, visibleSet) {
  const canvas = document.getElementById("rolling-chart");
  const tip = document.getElementById("rolling-tip");
  const dates = rolling.dates || [];
  const series = rolling.series || {};
  const names = Object.keys(series).filter((k) => visibleSet.has(k));

  function draw(hoverIdx = null) {
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    if (!dates.length || !names.length) return;

    const pad = { l: 44, r: 14, t: 12, b: 24 };
    const pw = Math.max(10, w - pad.l - pad.r);
    const ph = Math.max(10, h - pad.t - pad.b);

    let yMin = Infinity;
    let yMax = -Infinity;
    for (const name of names) {
      for (const v of series[name]) {
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      }
    }
    if (!Number.isFinite(yMin) || yMax <= yMin) {
      yMin = 0;
      yMax = 100;
    }
    const yPad = (yMax - yMin) * 0.08;
    yMin = Math.max(0, yMin - yPad);
    yMax += yPad;

    const xAt = (i) => pad.l + (i / Math.max(dates.length - 1, 1)) * pw;
    const yAt = (v) => pad.t + ph - ((v - yMin) / (yMax - yMin)) * ph;

    // Gridlines
    ctx.strokeStyle = "#1e2736";
    ctx.fillStyle = "#8b9bb4";
    ctx.font = "11px ui-monospace, monospace";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
      const val = yMin + ((yMax - yMin) * g) / 4;
      const y = yAt(val);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.fillText(val.toFixed(0), 6, y + 4);
    }

    // X labels
    const xTicks = [0, Math.floor((dates.length - 1) / 2), dates.length - 1];
    for (const idx of xTicks) {
      if (dates[idx]) {
        const x = xAt(idx);
        const lbl = dates[idx].slice(5);
        ctx.fillText(lbl, Math.min(x - 16, w - pad.r - 36), h - 6);
      }
    }

    // Lines
    for (const name of names) {
      const vals = series[name];
      ctx.strokeStyle = SERIES_COLORS[name] || "#94a3b8";
      ctx.lineWidth = name === "TRTM" ? 2.4 : 1.3;
      ctx.beginPath();
      vals.forEach((v, i) => {
        const x = xAt(i);
        const y = yAt(v);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    if (hoverIdx !== null && hoverIdx >= 0 && hoverIdx < dates.length) {
      const hx = xAt(hoverIdx);
      ctx.strokeStyle = "#475569";
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hx, pad.t);
      ctx.lineTo(hx, pad.t + ph);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  draw();
  window.addEventListener("resize", () => draw());

  canvas.onmousemove = (ev) => {
    const rect = canvas.getBoundingClientRect();
    const padL = 44;
    const padR = 14;
    const pw = Math.max(10, rect.width - padL - padR);
    const rel = Math.max(0, Math.min(1, (ev.clientX - rect.left - padL) / pw));
    const idx = Math.round(rel * Math.max(dates.length - 1, 0));
    draw(idx);
    const title = document.createElement("strong");
    title.textContent = String(dates[idx]);
    tip.replaceChildren(title);
    for (const name of names) {
      tip.appendChild(document.createElement("br"));
      tip.appendChild(document.createTextNode(`${name}: ${series[name][idx].toFixed(2)}%`));
    }
    tip.hidden = false;
    tip.style.left = `${Math.min(ev.clientX - rect.left + 12, rect.width - 170)}px`;
    tip.style.top = "10px";
  };

  canvas.onmouseleave = () => {
    tip.hidden = true;
    draw(null);
  };
}

function renderOutlyingnessChart(outData) {
  const canvas = document.getElementById("outlyingness-chart");
  const tip = document.getElementById("out-tip");
  const days = outData.days || [];

  function draw(hoverIdx = null) {
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    if (!days.length) return;

    const pad = { l: 44, r: 14, t: 10, b: 22 };
    const pw = Math.max(10, w - pad.l - pad.r);
    const ph = Math.max(10, h - pad.t - pad.b);

    const maxO = Math.max(...days.map((d) => d.outlyingness), 1);
    const barW = Math.max(2, pw / days.length - 1.5);

    ctx.strokeStyle = "#1e2736";
    ctx.fillStyle = "#8b9bb4";
    ctx.font = "11px ui-monospace, monospace";
    for (let g = 0; g <= 2; g++) {
      const val = (maxO * g) / 2;
      const y = pad.t + ph - (val / maxO) * ph;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.fillText(val.toFixed(0), 8, y + 4);
    }

    days.forEach((d, i) => {
      const x = pad.l + (i / days.length) * pw;
      const bh = (d.outlyingness / maxO) * ph;
      const y = pad.t + ph - bh;
      ctx.fillStyle = d.trimmed ? "#f43f5e" : "#475569";
      if (hoverIdx === i) ctx.fillStyle = d.trimmed ? "#fb7185" : "#38bdf8";
      ctx.fillRect(x, y, barW, bh);
    });
  }

  draw();
  window.addEventListener("resize", () => draw());

  canvas.onmousemove = (ev) => {
    const rect = canvas.getBoundingClientRect();
    const padL = 44;
    const padR = 14;
    const pw = Math.max(10, rect.width - padL - padR);
    const rel = Math.max(0, Math.min(0.999, (ev.clientX - rect.left - padL) / pw));
    const idx = Math.floor(rel * days.length);
    const d = days[idx];
    if (!d) return;
    draw(idx);
    tip.replaceChildren(
      document.createTextNode(String(d.date)),
      document.createElement("br"),
      document.createTextNode(`O_t(Z): ${d.outlyingness.toFixed(2)}`),
      document.createElement("br"),
      document.createTextNode(d.trimmed ? "TRIMMED (Crash)" : "Retained H*")
    );
    tip.hidden = false;
    tip.style.left = `${Math.min(ev.clientX - rect.left + 12, rect.width - 150)}px`;
    tip.style.top = "8px";
  };

  canvas.onmouseleave = () => {
    tip.hidden = true;
    draw(null);
  };
}

async function init() {
  const [health, summary, rolling, outlyingness] = await Promise.all([
    fetch("/api/health").then((r) => r.json()),
    fetch("/api/summary").then((r) => r.json()),
    fetch("/api/rolling").then((r) => r.json()),
    fetch("/api/outlyingness?limit=90").then((r) => r.json()),
  ]);

  document.getElementById("snapshot-date").textContent = `UTC: ${health.latest_snapshot_utc || "--"}`;
  document.getElementById("kpi-trtm-vol").textContent = `${summary.trtm_60d_vol_pct.toFixed(2)}%`;
  const diff = summary.trtm_60d_vol_pct - summary.equal_weight_60d_vol_pct;
  document.getElementById("kpi-vol-delta").textContent = `vs 1/N (${summary.equal_weight_60d_vol_pct.toFixed(2)}%): ${diff >= 0 ? "+" : ""}${diff.toFixed(2)}%`;
  document.getElementById("kpi-crashes").textContent = String(summary.screened_crash_count);
  document.getElementById("kpi-window").textContent = `${summary.window}-day screening window`;
  document.getElementById("kpi-alpha").textContent = summary.selected_alpha_cv.toFixed(2);
  document.getElementById("kpi-cond").textContent = summary.condition_number.toFixed(1);
  document.getElementById("kpi-assets").textContent = `N = ${summary.n_assets} assets`;

  // Estimator table
  const tbody = document.getElementById("estimator-tbody");
  tbody.replaceChildren();
  for (const row of summary.estimators || []) {
    const tr = document.createElement("tr");
    if (row.estimator === "TRTM") tr.className = "highlight";
    const cells = [
      { text: String(row.estimator), num: false },
      { text: row.latest_60d_vol_pct.toFixed(2), num: true },
      { text: row.full_ann_vol_pct.toFixed(2), num: true },
      { text: row.daily_turnover_pct.toFixed(2), num: true },
      { text: row.net_return_pct.toFixed(2), num: true },
    ];
    for (const cell of cells) {
      const td = document.createElement("td");
      if (cell.num) td.className = "num";
      td.textContent = cell.text;
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }

  // Rolling legend toggles
  const legend = document.getElementById("rolling-legend");
  const visible = new Set(DEFAULT_VISIBLE);
  for (const name of Object.keys(rolling.series || {})) {
    const btn = document.createElement("button");
    btn.className = `legend-btn${visible.has(name) ? "" : " off"}`;
    const dot = document.createElement("i");
    dot.className = "dot";
    dot.style.background = SERIES_COLORS[name] || "#94a3b8";
    btn.appendChild(dot);
    btn.appendChild(document.createTextNode(name));
    btn.onclick = () => {
      if (visible.has(name)) visible.delete(name);
      else visible.add(name);
      btn.className = `legend-btn${visible.has(name) ? "" : " off"}`;
      renderRollingChart(rolling, visible);
    };
    legend.appendChild(btn);
  }

  renderRollingChart(rolling, visible);
  renderOutlyingnessChart(outlyingness);
}

init().catch((err) => {
  const pill = document.getElementById("health-pill");
  pill.textContent = "ERROR";
  pill.style.color = "#f43f5e";
  console.error(err);
});
