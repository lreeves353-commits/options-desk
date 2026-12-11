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
  const side = t === "p" || t === "put" ? "Put" : "Call";
  const struct = String(row.structure || "debit").toLowerCase() === "credit" ? "Cr" : "Db";
  const src = row.source ? ` · ${row.source}` : "";
  return `${side} ${struct}${src}`;
}

function selectedStrategyIds() {
  return [...document.querySelectorAll("#strategy-picks input[type=checkbox]:checked")].map(
    (el) => el.value
  );
}

function setStrategyChecks(ids) {
  const set = new Set(ids || []);
  document.querySelectorAll("#strategy-picks input[type=checkbox]").forEach((el) => {
    el.checked = set.has(el.value);
    el.closest("label")?.classList.toggle("on", el.checked);
  });
}

function renderStrategyPicks(choices, selected) {
  const box = document.getElementById("strategy-picks");
  if (!box || !Array.isArray(choices) || !choices.length) return;
  const selectedSet = new Set(selected && selected.length ? selected : [choices[0].id]);
  box.innerHTML = choices
    .map((c) => {
      const on = selectedSet.has(c.id);
      return `<label class="pick${on ? " on" : ""}">
        <input type="checkbox" value="${c.id}" ${on ? "checked" : ""} />
        <span>${c.label}</span>
      </label>`;
    })
    .join("");
  box.querySelectorAll("input").forEach((el) => {
    el.addEventListener("change", () => {
      el.closest("label")?.classList.toggle("on", el.checked);
    });
  });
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

function renderMetrics(rows) {
  const body = document.getElementById("metrics-body");
  const status = document.getElementById("metrics-status");
  if (!body) return;
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="12" class="empty">No metrics yet</td></tr>`;
    return;
  }
  body.innerHTML = rows
    .map((r) => {
      const ivr = r.iv_rank == null ? "—" : Number(r.iv_rank).toFixed(0);
      const edgeCls = r.overpriced ? "loss" : "gain";
      return `<tr>
        <td>${r.symbol}</td>
        <td>${ivr}</td>
        <td>${r.iv != null ? Number(r.iv).toFixed(1) : "—"}</td>
        <td>${r.delta != null ? Number(r.delta).toFixed(2) : "—"}</td>
        <td>${r.theta != null ? Number(r.theta).toFixed(3) : "—"}</td>
        <td>${r.pop_pct != null ? Number(r.pop_pct).toFixed(0) : "—"}</td>
        <td>${r.expected_move != null ? money(r.expected_move) : "—"}</td>
        <td>${r.ma50 != null ? Number(r.ma50).toFixed(1) : "—"}</td>
        <td>${r.ma200 != null ? Number(r.ma200).toFixed(1) : "—"}</td>
        <td>${r.rsi != null ? Number(r.rsi).toFixed(0) : "—"}</td>
        <td class="${edgeCls}">${r.edge_pct != null ? Number(r.edge_pct).toFixed(1) : "—"}</td>
        <td>${r.trend || "—"}</td>
      </tr>`;
    })
    .join("");
  if (status) {
    status.textContent = `${rows.length} names · IV Rank / Δ / Θ / POP / expected move / MAs / RSI · Edge% = market vs fair BS`;
  }
}

async function loadMetrics() {
  const btn = document.getElementById("refresh-metrics");
  const status = document.getElementById("metrics-status");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Scanning…";
  }
  if (status) status.textContent = "Fetching realized-vol IV proxy and Greeks…";
  try {
    const res = await fetch("/api/metrics");
    const data = await res.json();
    if (!res.ok || !data.ok) {
      if (status) status.textContent = data.error || "Metrics scan failed";
      return;
    }
    renderMetrics(data.rows || []);
  } catch (err) {
    if (status) status.textContent = String(err);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Refresh scan";
    }
  }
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
  const stratLabel =
    Array.isArray(bot.strategies) && bot.strategies.length > 1
      ? `ensemble (${bot.strategies.length})`
      : bot.name || "momentum";
  const items = [
    ["Strategy", stratLabel],
    ["Models", Array.isArray(bot.strategies) ? bot.strategies.join(", ") : "—"],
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

  const picks = document.getElementById("strategy-picks");
  if (picks && Array.isArray(bot.strategy_choices) && bot.strategy_choices.length) {
    const needBuild =
      picks.children.length !== bot.strategy_choices.length ||
      [...picks.querySelectorAll("input")].some(
        (el, i) => el.value !== bot.strategy_choices[i]?.id
      );
    if (needBuild) {
      renderStrategyPicks(bot.strategy_choices, bot.strategies || [bot.name]);
    } else if (Array.isArray(bot.strategies) && bot.strategies.length) {
      setStrategyChecks(bot.strategies);
    }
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

function selectedSimMode() {
  const picked = document.querySelector('input[name="sim-mode"]:checked');
  return picked?.value === "compare" ? "compare" : "ensemble";
}

function setSimMode(mode) {
  const value = mode === "compare" ? "compare" : "ensemble";
  document.querySelectorAll('input[name="sim-mode"]').forEach((el) => {
    el.checked = el.value === value;
    el.closest("label")?.classList.toggle("on", el.checked);
  });
}

function renderCompareTable(rows, winnerId) {
  const wrap = document.getElementById("sim-compare-wrap");
  const body = document.getElementById("sim-compare-body");
  if (!wrap || !body) return;
  if (!Array.isArray(rows) || !rows.length) {
    wrap.hidden = true;
    body.innerHTML = "";
    return;
  }
  wrap.hidden = false;
  body.innerHTML = rows
    .map((row, i) => {
      const m = row.metrics || {};
      const ret = Number(m.total_return_pct || 0);
      const cls = ret >= 0 ? "gain" : "loss";
      const win = row.id === winnerId || i === 0 ? " winner" : "";
      return `<tr class="${win.trim()}">
        <td>${i + 1}</td>
        <td>${row.label || row.id}</td>
        <td class="${cls}">${pct(ret)}</td>
        <td>${pct(m.cagr_pct || 0)}</td>
        <td>${Number(m.max_drawdown_pct || 0).toFixed(2)}%</td>
        <td>${Number(m.sharpe || 0).toFixed(2)}</td>
        <td>${Math.round(m.trades || 0)}</td>
        <td>${Number(m.win_rate_pct || 0).toFixed(1)}%</td>
        <td>${money(m.ending_capital || 0)}</td>
      </tr>`;
    })
    .join("");
}

function renderSimMetrics(payload) {
  const box = document.getElementById("sim-metrics");
  const status = document.getElementById("sim-status");
  const m = payload.metrics || {};
  const compareRows = Array.isArray(payload.comparisons) ? payload.comparisons : [];
  const isCompare = payload.mode === "compare" || compareRows.length > 0;

  if (isCompare) {
    setSimMode("compare");
    renderCompareTable(compareRows, payload.winner);
  } else {
    setSimMode("ensemble");
    renderCompareTable([]);
  }

  if (!Object.keys(m).length && !compareRows.length) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const modes = Array.isArray(payload.strategies) && payload.strategies.length
    ? payload.strategies
    : [payload.strategy || "momentum"];
  if (!isCompare) setStrategyChecks(modes);

  let stratLabel;
  if (isCompare) {
    const winnerLabel =
      compareRows.find((r) => r.id === payload.winner)?.label || payload.winner || "—";
    stratLabel = `compare ${compareRows.length} strategies · winner ${winnerLabel}`;
  } else {
    stratLabel = modes.length > 1 ? `ensemble (${modes.length} models)` : modes[0];
  }
  status.textContent = `${stratLabel} · ${payload.start || "—"} → ${payload.end || "—"} · ran ${
    payload.ran_at ? new Date(payload.ran_at).toLocaleString() : "earlier"
  }`;
  const cards = [
    ["Ending equity", money(m.ending_capital)],
    ["Total return", pct(m.total_return_pct)],
    ["CAGR", pct(m.cagr_pct)],
    ["Max drawdown", `${Number(m.max_drawdown_pct || 0).toFixed(2)}%`],
    ["Sharpe", Number(m.sharpe || 0).toFixed(2)],
    ["Trades", String(Math.round(m.trades || 0))],
    ["Win rate", `${Number(m.win_rate_pct || 0).toFixed(1)}%`],
  ];
  if (isCompare) {
    cards.unshift(["Winner", compareRows[0]?.label || payload.winner || "—"]);
  }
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
    document.getElementById("cycle-meta").textContent = isCompare
      ? "Showing winner strategy equity curve from compare-all simulation"
      : "Showing historical simulation equity curve";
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
  const compare = selectedSimMode() === "compare";
  let strategies = selectedStrategyIds();
  if (compare && !strategies.length) {
    document.querySelectorAll("#strategy-picks input").forEach((el) => {
      el.checked = true;
      el.closest("label")?.classList.add("on");
    });
    strategies = selectedStrategyIds();
  }
  if (!strategies.length) {
    status.textContent = "Select at least one model";
    return;
  }
  const label = compare
    ? `all ${strategies.length} strategies separately`
    : strategies.length > 1
      ? `ensemble (${strategies.length} models)`
      : strategies[0];
  btn.disabled = true;
  btn.textContent = "Simulating…";
  status.textContent = compare
    ? `Comparing ${strategies.length} strategies on the same history — this can take several minutes…`
    : `Running ${label} on historical data — this can take 1–3 minutes…`;
  try {
    const res = await fetch("/api/backtest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ start, end, strategies, compare, seed_chart: true }),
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
document.getElementById("strat-all")?.addEventListener("click", () => {
  document.querySelectorAll("#strategy-picks input").forEach((el) => {
    el.checked = true;
    el.closest("label")?.classList.add("on");
  });
});
document.getElementById("strat-clear")?.addEventListener("click", () => {
  document.querySelectorAll("#strategy-picks input").forEach((el) => {
    el.checked = false;
    el.closest("label")?.classList.remove("on");
  });
});
document.querySelectorAll('input[name="sim-mode"]').forEach((el) => {
  el.addEventListener("change", () => {
    document.querySelectorAll('input[name="sim-mode"]').forEach((radio) => {
      radio.closest("label")?.classList.toggle("on", radio.checked);
    });
    if (el.value === "compare" && el.checked) {
      document.querySelectorAll("#strategy-picks input").forEach((box) => {
        box.checked = true;
        box.closest("label")?.classList.add("on");
      });
    }
  });
});
const metricsBtn = document.getElementById("refresh-metrics");
if (metricsBtn) metricsBtn.addEventListener("click", loadMetrics);
refresh();
loadLastSim();
loadMetrics();
setInterval(refresh, 15000);
