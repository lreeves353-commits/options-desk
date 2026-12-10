const money = (n) =>
  Number(n).toLocaleString(undefined, { style: "currency", currency: "USD" });

const pct = (n) => `${n >= 0 ? "+" : ""}${Number(n).toFixed(2)}%`;

let chart;

function ensureChart(labels, values) {
  const ctx = document.getElementById("equity-chart");
  if (!ctx) return;
  if (chart) {
    chart.data.labels = labels;
    chart.data.datasets[0].data = values;
    chart.update("none");
    return;
  }
  chart = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          data: values,
          borderColor: "#1f6f54",
          backgroundColor: "rgba(31, 111, 84, 0.12)",
          fill: true,
          tension: 0.25,
          pointRadius: 0,
          borderWidth: 2,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: true,
      plugins: { legend: { display: false } },
      scales: {
        x: {
          ticks: {
            maxTicksLimit: 8,
            color: "#5a6b62",
            font: { family: "IBM Plex Mono", size: 10 },
          },
          grid: { color: "rgba(20,32,26,0.06)" },
        },
        y: {
          ticks: {
            color: "#5a6b62",
            font: { family: "IBM Plex Mono", size: 10 },
            callback: (v) => `$${Number(v).toLocaleString()}`,
          },
          grid: { color: "rgba(20,32,26,0.06)" },
        },
      },
    },
  });
}

function spreadTypeLabel(row) {
  const raw =
    row.spread_type ||
    row.long_call?.right ||
    (row.long_call?.right === "P" ? "put" : "call");
  const t = String(raw).toLowerCase();
  if (t === "p" || t === "put") return "Put";
  return "Call";
}

function renderOpen(rows) {
  const body = document.getElementById("open-body");
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="7" class="empty">No open spreads</td></tr>`;
    return;
  }
  body.innerHTML = rows
    .map((p) => {
      const spread = `${p.long_call?.strike}/${p.short_call?.strike}`;
      const mark = p.mark != null ? money(p.mark) : "—";
      return `<tr>
        <td>${p.id}</td>
        <td>${p.underlying}</td>
        <td>${spreadTypeLabel(p)}</td>
        <td>${spread}</td>
        <td>${p.contracts}</td>
        <td>${money(p.debit_paid)}</td>
        <td>${mark}</td>
      </tr>`;
    })
    .join("");
}

function renderClosed(rows) {
  const body = document.getElementById("closed-body");
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="6" class="empty">No closed trades yet</td></tr>`;
    return;
  }
  body.innerHTML = rows
    .map((t) => {
      const pnl = Number(t.pnl || 0);
      const cls = pnl >= 0 ? "gain" : "loss";
      return `<tr>
        <td>${t.id}</td>
        <td>${t.underlying}</td>
        <td>${spreadTypeLabel(t)}</td>
        <td class="${cls}">${money(pnl)}</td>
        <td>${t.exit_reason || "—"}</td>
        <td>${t.closed_on || "—"}</td>
      </tr>`;
    })
    .join("");
}

function renderFacts(data) {
  const bot = data.bot;
  const bt = data.backtest_metrics || {};
  const items = [
    ["Strategy", bot.name || "momentum"],
    ["Universe", (bot.universe || []).join(", ")],
    ["Poll", `${bot.poll_seconds}s`],
    ["Cycles", String(bot.cycles)],
    ["Started", bot.started_at ? new Date(bot.started_at).toLocaleString() : "—"],
    ["Last cycle", bot.last_cycle_at ? new Date(bot.last_cycle_at).toLocaleString() : "—"],
    ["Backtest return", bt.total_return_pct != null ? pct(bt.total_return_pct) : "—"],
    ["Backtest max DD", bt.max_drawdown_pct != null ? `${Number(bt.max_drawdown_pct).toFixed(2)}%` : "—"],
  ];
  document.getElementById("facts").innerHTML = items
    .map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`)
    .join("");
}

async function refresh() {
  const res = await fetch("/api/status");
  const data = await res.json();
  const a = data.account;
  const bot = data.bot;

  document.getElementById("equity").textContent = money(a.equity);
  document.getElementById("cash").textContent = money(a.cash);
  document.getElementById("open-count").textContent = String(a.open_count);

  const win = a.win_rate_pct == null ? "—" : `${a.win_rate_pct.toFixed(0)}%`;
  document.getElementById("closed-win").textContent = `${a.closed_count} / ${win}`;

  const pnlEl = document.getElementById("pnl");
  pnlEl.textContent = `${money(a.pnl)} (${pct(a.pnl_pct)})`;
  pnlEl.className = `sub ${a.pnl >= 0 ? "gain" : "loss"}`;

  const pulse = document.getElementById("pulse");
  const statusText = document.getElementById("status-text");
  const err = document.getElementById("error-line");
  if (bot.last_error) {
    pulse.className = "pulse err";
    statusText.textContent = "error";
    err.hidden = false;
    err.textContent = bot.last_error;
  } else if (bot.running) {
    pulse.className = "pulse live";
    statusText.textContent = "live";
    err.hidden = true;
  } else {
    pulse.className = "pulse";
    statusText.textContent = "idle";
  }

  const hist = data.equity_history || [];
  const labels = hist.map((h) => {
    const d = new Date(h.ts);
    return Number.isNaN(d.getTime()) ? h.ts : d.toLocaleDateString();
  });
  const values = hist.map((h) => h.equity);
  ensureChart(labels, values);

  document.getElementById("cycle-meta").textContent = a.updated_at
    ? `As of ${a.asof || "—"} · updated ${new Date(a.updated_at).toLocaleString()}`
    : "Seeded from backtest until the first live paper cycle";

  renderOpen(data.open_positions || []);
  renderClosed(data.closed_positions || []);
  renderFacts(data);

  const sel = document.getElementById("sim-strategy");
  if (sel && Array.isArray(bot.strategy_choices) && bot.strategy_choices.length) {
    const current = sel.value;
    const ids = new Set(bot.strategy_choices.map((c) => c.id));
    if ([...sel.options].some((o) => !ids.has(o.value)) || sel.options.length !== bot.strategy_choices.length) {
      sel.innerHTML = bot.strategy_choices
        .map((c) => `<option value="${c.id}">${c.label}</option>`)
        .join("");
      if (ids.has(current)) sel.value = current;
    }
  }
  if (sel && bot.name && [...sel.options].some((o) => o.value === bot.name)) {
    sel.value = bot.name;
  }
}

async function runCycle() {
  const btn = document.getElementById("run-cycle");
  btn.disabled = true;
  btn.textContent = "Running…";
  try {
    await fetch("/api/cycle", { method: "POST" });
    await refresh();
  } finally {
    btn.disabled = false;
    btn.textContent = "Run cycle now";
  }
}

function renderSimMetrics(payload) {
  const box = document.getElementById("sim-metrics");
  const status = document.getElementById("sim-status");
  const m = payload.metrics || {};
  if (!Object.keys(m).length) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const strat = payload.strategy || "momentum";
  if (document.getElementById("sim-strategy")) {
    document.getElementById("sim-strategy").value = strat;
  }
  status.textContent = `${strat} · ${payload.start || "—"} → ${payload.end || "—"} · ran ${
    payload.ran_at ? new Date(payload.ran_at).toLocaleString() : "earlier"
  }`;
  const cards = [
    ["Ending equity", money(m.ending_capital)],
    ["Total return", pct(m.total_return_pct)],
    ["CAGR", pct(m.cagr_pct)],
    ["Max drawdown", `${Number(m.max_drawdown_pct).toFixed(2)}%`],
    ["Sharpe", Number(m.sharpe).toFixed(2)],
    ["Trades", String(Math.round(m.trades || 0))],
    ["Win rate", `${Number(m.win_rate_pct).toFixed(1)}%`],
  ];
  box.innerHTML = cards
    .map(
      ([label, value]) =>
        `<div class="metric"><span class="label">${label}</span><span class="value" style="font-size:1.1rem">${value}</span></div>`
    )
    .join("");

  if (payload.equity_curve?.length) {
    const labels = payload.equity_curve.map((h) => {
      const d = new Date(h.ts);
      return Number.isNaN(d.getTime()) ? h.ts : d.toLocaleDateString();
    });
    const values = payload.equity_curve.map((h) => h.equity);
    ensureChart(labels, values);
    document.getElementById("cycle-meta").textContent =
      "Showing historical simulation equity curve";
  }
}

async function loadLastSim() {
  try {
    const res = await fetch("/api/backtest");
    if (!res.ok) return;
    const data = await res.json();
    if (data.ok) renderSimMetrics(data);
  } catch {
    /* ignore */
  }
}

async function runSimulation(event) {
  event.preventDefault();
  const btn = document.getElementById("run-sim");
  const status = document.getElementById("sim-status");
  const start = document.getElementById("sim-start").value;
  const end = document.getElementById("sim-end").value;
  const strategy = document.getElementById("sim-strategy").value;
  btn.disabled = true;
  btn.textContent = "Simulating…";
  status.textContent = `Running ${strategy} on historical data — this can take 1–3 minutes…`;
  try {
    const res = await fetch("/api/backtest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ start, end, strategy, seed_chart: true }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      status.textContent = data.error || "Simulation failed";
      return;
    }
    renderSimMetrics(data);
    await refresh();
  } catch (err) {
    status.textContent = String(err);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run simulation";
  }
}

document.getElementById("run-cycle").addEventListener("click", runCycle);
document.getElementById("sim-form").addEventListener("submit", runSimulation);
refresh();
loadLastSim();
setInterval(refresh, 15000);
