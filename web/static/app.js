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

function renderOpen(rows) {
  const body = document.getElementById("open-body");
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="6" class="empty">No open spreads</td></tr>`;
    return;
  }
  body.innerHTML = rows
    .map((p) => {
      const spread = `${p.long_call?.strike}/${p.short_call?.strike}`;
      const mark = p.mark != null ? money(p.mark) : "—";
      return `<tr>
        <td>${p.id}</td>
        <td>${p.underlying}</td>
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
    body.innerHTML = `<tr><td colspan="5" class="empty">No closed trades yet</td></tr>`;
    return;
  }
  body.innerHTML = rows
    .map((t) => {
      const pnl = Number(t.pnl || 0);
      const cls = pnl >= 0 ? "gain" : "loss";
      return `<tr>
        <td>${t.id}</td>
        <td>${t.underlying}</td>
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
    ["Strategy", bot.name],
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

document.getElementById("run-cycle").addEventListener("click", runCycle);
refresh();
setInterval(refresh, 15000);
