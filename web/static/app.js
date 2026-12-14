const money = (n) => {
  const x = Number(n);
  if (!Number.isFinite(x)) return "—";
  return x.toLocaleString(undefined, { style: "currency", currency: "USD" });
};

const pct = (n) => {
  const x = Number(n);
  if (!Number.isFinite(x)) return "—";
  return `${x >= 0 ? "+" : ""}${x.toFixed(2)}%`;
};

let chart;
let universeSymbols = [];
let universePresets = [];
let universeDirty = false;
let currentMethod = "options";
let optionsChoices = [];
let dayChoices = [];
let methodSwitching = false;
let currentUser = null;
let pelosiTickers = [];
let pelosiSelecting = false;
let deskSelectionBusy = false;
let selectionEpoch = 0;

function setAccountUi(user) {
  currentUser = user;
  const label = document.getElementById("account-label");
  const openBtn = document.getElementById("auth-open");
  const logoutBtn = document.getElementById("auth-logout");
  const logsPanel = document.getElementById("logs-panel");
  if (label) label.textContent = user?.email || "Guest";
  if (openBtn) openBtn.hidden = Boolean(user);
  if (logoutBtn) logoutBtn.hidden = !user;
  if (logsPanel) {
    const show = Boolean(user?.can_view_logs);
    logsPanel.hidden = !show;
    if (show) loadLogs();
  }
}

async function refreshAuth() {
  try {
    const res = await fetch("/api/auth/me", { credentials: "same-origin" });
    const data = await res.json();
    setAccountUi(data.authenticated ? data.user : null);
  } catch {
    setAccountUi(null);
  }
}

function showAuthError(message) {
  const err = document.getElementById("auth-error");
  if (!err) return;
  err.textContent = message || "Auth failed";
  err.hidden = false;
}

function openAuthDialog() {
  const dlg = document.getElementById("auth-dialog");
  const err = document.getElementById("auth-error");
  if (err) {
    err.hidden = true;
    err.textContent = "";
  }
  if (!dlg) return;
  if (typeof dlg.showModal === "function") {
    if (!dlg.open) dlg.showModal();
  } else {
    dlg.setAttribute("open", "");
  }
  document.getElementById("auth-email")?.focus();
}

async function submitAuth(mode) {
  const email = document.getElementById("auth-email")?.value?.trim() || "";
  const password = document.getElementById("auth-password")?.value || "";
  const submitBtn = document.getElementById("auth-submit");
  const registerBtn = document.getElementById("auth-register");
  if (!email || !email.includes("@")) {
    showAuthError("Enter a valid email address");
    document.getElementById("auth-email")?.focus();
    return;
  }
  if (password.length < 8) {
    showAuthError("Password must be at least 8 characters");
    document.getElementById("auth-password")?.focus();
    return;
  }
  const err = document.getElementById("auth-error");
  if (err) {
    err.hidden = true;
    err.textContent = "";
  }
  if (submitBtn) submitBtn.disabled = true;
  if (registerBtn) registerBtn.disabled = true;
  const path = mode === "register" ? "/api/auth/register" : "/api/auth/login";
  try {
    const res = await fetch(path, {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password }),
    });
    let data = {};
    try {
      data = await res.json();
    } catch {
      data = {};
    }
    if (!res.ok || !data.ok) {
      showAuthError(data.error || (mode === "register" ? "Could not create account" : "Invalid email or password"));
      return;
    }
    document.getElementById("auth-dialog")?.close?.();
    document.getElementById("auth-dialog")?.removeAttribute("open");
    setAccountUi(data.user || null);
  } catch (e) {
    showAuthError(String(e));
  } finally {
    if (submitBtn) submitBtn.disabled = false;
    if (registerBtn) registerBtn.disabled = false;
  }
}

async function logout() {
  await fetch("/api/auth/logout", { method: "POST", credentials: "same-origin" });
  setAccountUi(null);
}

async function loadLogs() {
  const body = document.getElementById("logs-body");
  const status = document.getElementById("logs-status");
  if (!body) return;
  if (!currentUser?.can_view_logs) {
    body.innerHTML = `<tr><td colspan="6" class="empty">Admin only</td></tr>`;
    return;
  }
  try {
    const res = await fetch("/api/logs?limit=150", { credentials: "same-origin" });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      body.innerHTML = `<tr><td colspan="6" class="empty">${data.error || "Denied"}</td></tr>`;
      if (status) status.textContent = data.error || "Could not load logs";
      return;
    }
    if (status) {
      status.textContent = `Your IP ${data.ip || "—"} · ${data.events?.length || 0} events · admin ${data.admin || ""}`;
    }
    const rows = data.events || [];
    if (!rows.length) {
      body.innerHTML = `<tr><td colspan="6" class="empty">No events yet</td></tr>`;
      return;
    }
    body.innerHTML = rows
      .map((row) => {
        const ts = String(row.ts || "").replace("T", " ").slice(0, 19);
        return `<tr>
          <td>${ts}</td>
          <td>${row.ip || "—"}</td>
          <td>${row.email || row.username || "—"}</td>
          <td>${row.action || "—"}</td>
          <td>${row.path || "—"}</td>
          <td>${row.status ?? "—"}</td>
        </tr>`;
      })
      .join("");
  } catch (e) {
    body.innerHTML = `<tr><td colspan="6" class="empty">${String(e)}</td></tr>`;
  }
}

function normalizeTicker(raw) {
  return String(raw || "")
    .trim()
    .toUpperCase()
    .replace(/[^A-Z0-9.\-^]/g, "");
}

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
  const struct = String(row.structure || "").toLowerCase();
  if (struct === "equity" || row.side || row.shares != null) {
    const side = String(row.side || row.spread_type || "long").toLowerCase();
    const src = row.source ? ` · ${row.source}` : "";
    return `${side === "short" ? "Short" : "Long"}${src}`;
  }
  const raw =
    row.spread_type ||
    row.long_call?.right ||
    (row.long_call?.right === "P" ? "put" : "call");
  const t = String(raw).toLowerCase();
  const side = t === "p" || t === "put" ? "Put" : "Call";
  const kind = String(row.structure || "debit").toLowerCase() === "credit" ? "Cr" : "Db";
  const src = row.source ? ` · ${row.source}` : "";
  return `${side} ${kind}${src}`;
}

function selectedMethod() {
  const picked = document.querySelector('input[name="trade-method"]:checked');
  return picked?.value === "day" ? "day" : "options";
}

function setTradeMethod(method, { silent = false } = {}) {
  const value = method === "day" ? "day" : "options";
  currentMethod = value;
  document.querySelectorAll('input[name="trade-method"]').forEach((el) => {
    el.checked = el.value === value;
    el.closest("label")?.classList.toggle("on", el.checked);
  });
  const sub = document.getElementById("sim-subtitle");
  if (sub) {
    sub.textContent =
      value === "day"
        ? "Replay past prices with auto day-trading equity models"
        : "Replay past prices with synthetic options";
  }
  const metricsPanel = document.getElementById("metrics-panel");
  if (metricsPanel) metricsPanel.hidden = value === "day";
  updateOpenHead(value);
  if (!silent) {
    const choices = value === "day" ? dayChoices : optionsChoices;
    if (choices.length) renderStrategyPicks(choices, choices.map((c) => c.id).slice(0, 5));
  }
}

function updateOpenHead(method) {
  const head = document.getElementById("open-head");
  if (!head) return;
  if (method === "day") {
    head.innerHTML = `<tr>
      <th>ID</th><th>Ticker</th><th>Side</th><th>Entry</th><th>Shares</th><th>Mark</th><th>Value</th>
    </tr>`;
  } else {
    head.innerHTML = `<tr>
      <th>ID</th><th>Ticker</th><th>Type</th><th>Spread</th><th>Qty</th><th>Debit</th><th>Mark</th>
    </tr>`;
  }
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

let lastStrategyReturns = {};

function formatStrategyLabel(choice) {
  const base = String(choice.label || choice.id || "");
  // Prefer live compare/sim return when available; keep baked-in (+N%) otherwise.
  const live = lastStrategyReturns[choice.id];
  if (live == null || !Number.isFinite(Number(live))) return base;
  const cleaned = base.replace(/\s*\([+-]?[0-9]+(?:\.[0-9]+)?%\)\s*$/, "").trim();
  return `${cleaned} (${pct(live)})`;
}

function renderStrategyPicks(choices, selected) {
  const box = document.getElementById("strategy-picks");
  if (!box || !Array.isArray(choices) || !choices.length) return;
  const selectedSet = new Set(selected && selected.length ? selected : [choices[0].id]);
  box.innerHTML = choices
    .map((c) => {
      const on = selectedSet.has(c.id);
      const label = formatStrategyLabel(c);
      return `<label class="pick${on ? " on" : ""}">
        <input type="checkbox" value="${c.id}" ${on ? "checked" : ""} />
        <span>${label}</span>
      </label>`;
    })
    .join("");
  box.querySelectorAll("input").forEach((el) => {
    el.addEventListener("change", () => {
      if (isPelosiMode(el.value)) {
        // Clicking her model always selects the copy desk. A second click
        // must not toggle her off, which looked like the box deselecting.
        selectPelosiOnly(el.value);
        applyPelosiBookNow();
      } else {
        el.closest("label")?.classList.toggle("on", el.checked);
      }
      persistDeskSelection();
    });
  });
}

function isPelosiMode(id) {
  return id === "pelosi" || id === "day_pelosi";
}

function pelosiSelected() {
  return selectedStrategyIds().some(isPelosiMode);
}

function selectPelosiOnly(id) {
  document.querySelectorAll("#strategy-picks input[type=checkbox]").forEach((box) => {
    const on = box.value === id;
    box.checked = on;
    box.closest("label")?.classList.toggle("on", on);
  });
}

function applyPelosiBookNow() {
  const preset = universePresets.find((p) => p.id === "pelosi");
  const symbols = (pelosiTickers.length ? pelosiTickers : preset?.symbols) || [];
  if (symbols.length < 2) return;
  universeDirty = false;
  renderUniverseChips(symbols);
  setUniverseStatus(`Pelosi stocks selected automatically · ${symbols.length} tickers`);
}

async function persistDeskSelection() {
  const strategies = selectedStrategyIds();
  if (!strategies.length) return;
  const epoch = ++selectionEpoch;
  deskSelectionBusy = true;
  pelosiSelecting = pelosiSelected();
  try {
    const res = await fetch("/api/method", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ method: selectedMethod(), strategies }),
    });
    const data = await res.json();
    if (epoch !== selectionEpoch) return;
    if (res.ok && data.ok) {
      if (Array.isArray(data.strategies) && data.strategies.length) {
        setStrategyChecks(data.strategies);
      }
      if (Array.isArray(data.symbols) && data.symbols.length) {
        renderUniverseChips(data.symbols);
        universeDirty = false;
        if (pelosiSelected()) {
          pelosiTickers = data.symbols;
          setUniverseStatus(`Pelosi stocks selected automatically · ${data.symbols.length} tickers`);
        } else {
          setUniverseStatus(`${data.symbols.length} tickers active`);
        }
      }
      const simStatus = document.getElementById("sim-status");
      const runBtn = document.getElementById("run-sim");
      if (simStatus && !runBtn?.disabled) {
        simStatus.textContent = pelosiSelected()
          ? `Nancy Pelosi copy selected · ${selectedMethod()} desk is copying her disclosed stocks`
          : `${selectedStrategyIds().join(", ")} selected`;
      }
      if (data.cycle_error && simStatus) {
        simStatus.textContent = data.cycle_error;
      }
      loadMetrics();
      await refresh();
    }
  } catch {
    /* keep local checks; next method switch or sim will retry */
  } finally {
    if (epoch === selectionEpoch) {
      pelosiSelecting = false;
      deskSelectionBusy = false;
    }
  }
}

function setUniverseStatus(msg) {
  const el = document.getElementById("universe-status");
  if (el) el.textContent = msg;
}

function renderUniversePresets(presets) {
  const box = document.getElementById("universe-presets");
  if (!box) return;
  universePresets = Array.isArray(presets) ? presets : [];
  box.innerHTML = universePresets
    .map(
      (p) =>
        `<button type="button" class="btn ghost" data-preset="${p.id}">${p.label}</button>`
    )
    .join("");
  box.querySelectorAll("button[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => applyUniversePreset(btn.dataset.preset));
  });
}

function renderUniverseChips(symbols) {
  const box = document.getElementById("universe-chips");
  if (!box) return;
  universeSymbols = Array.isArray(symbols) ? [...symbols] : [];
  if (!universeSymbols.length) {
    box.innerHTML = `<span class="empty">No tickers yet — add at least two</span>`;
    return;
  }
  box.innerHTML = universeSymbols
    .map(
      (sym) =>
        `<span class="universe-chip"><span>${sym}</span><button type="button" data-remove="${sym}" aria-label="Remove ${sym}">×</button></span>`
    )
    .join("");
  box.querySelectorAll("button[data-remove]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sym = btn.dataset.remove;
      universeSymbols = universeSymbols.filter((s) => s !== sym);
      universeDirty = true;
      renderUniverseChips(universeSymbols);
      setUniverseStatus(`${universeSymbols.length} tickers · unsaved changes`);
    });
  });
}

function syncUniverseFromBot(bot) {
  if (!bot) return;
  if (Array.isArray(bot.universe_presets) && bot.universe_presets.length) {
    const need =
      !universePresets.length ||
      universePresets.length !== bot.universe_presets.length ||
      universePresets.some((p, i) => p.id !== bot.universe_presets[i]?.id);
    if (need) renderUniversePresets(bot.universe_presets);
  }
  if (universeDirty || pelosiSelecting) return;
  if (Array.isArray(bot.universe)) {
    const same =
      universeSymbols.length === bot.universe.length &&
      universeSymbols.every((s, i) => s === bot.universe[i]);
    if (!same) {
      renderUniverseChips(bot.universe);
      setUniverseStatus(`${bot.universe.length} tickers active`);
    }
  }
}

async function saveUniverse(symbols, preset = null) {
  const status = document.getElementById("universe-status");
  const saveBtn = document.getElementById("universe-save");
  if (saveBtn) saveBtn.disabled = true;
  try {
    const body = preset ? { preset } : { symbols };
    const res = await fetch("/api/universe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      setUniverseStatus(data.error || "Could not save universe");
      return false;
    }
    universeDirty = false;
    renderUniverseChips(data.symbols || []);
    setUniverseStatus(`Saved ${data.symbols.length} tickers · paper + sims will use this book`);
    await refresh();
    loadMetrics();
    return true;
  } catch (err) {
    if (status) status.textContent = String(err);
    return false;
  } finally {
    if (saveBtn) saveBtn.disabled = false;
  }
}

async function applyUniversePreset(presetId) {
  const preset = universePresets.find((p) => p.id === presetId);
  if (!preset) return;
  universeDirty = false;
  renderUniverseChips(preset.symbols || []);
  setUniverseStatus(`Applying ${preset.label}…`);
  await saveUniverse(preset.symbols || [], preset.id);
}

function addUniverseTicker(raw) {
  const parts = String(raw || "")
    .split(/[\s,;]+/)
    .map(normalizeTicker)
    .filter(Boolean);
  if (!parts.length) {
    setUniverseStatus("Enter a ticker symbol");
    return;
  }
  let added = 0;
  for (const sym of parts) {
    if (universeSymbols.includes(sym)) continue;
    if (universeSymbols.length >= 30) {
      setUniverseStatus("Max 30 tickers");
      break;
    }
    universeSymbols.push(sym);
    added += 1;
  }
  if (!added) {
    setUniverseStatus("Already in the book");
    return;
  }
  universeDirty = true;
  renderUniverseChips(universeSymbols);
  setUniverseStatus(`Added ${parts.join(", ")} · unsaved changes`);
}

function renderOpen(rows) {
  const body = document.getElementById("open-body");
  const day = currentMethod === "day";
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="7" class="empty">${
      day ? "No open day trades" : "No open spreads"
    }</td></tr>`;
    return;
  }
  body.innerHTML = rows
    .map((p) => {
      if (day || p.structure === "equity" || p.shares != null) {
        const shares = p.shares ?? p.contracts ?? 0;
        const mark = p.mark != null ? Number(p.mark) : null;
        const value = mark != null ? money(mark * shares) : "—";
        return `<tr>
          <td>${p.id}</td>
          <td>${p.underlying}</td>
          <td>${spreadTypeLabel(p)}</td>
          <td>${money(p.entry_price ?? p.debit_paid)}</td>
          <td>${shares}</td>
          <td>${mark != null ? money(mark) : "—"}</td>
          <td>${value}</td>
        </tr>`;
      }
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

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderPelosi(payload) {
  const body = document.getElementById("pelosi-body");
  const status = document.getElementById("pelosi-status");
  if (!body) return;
  const trades = Array.isArray(payload?.trades) ? payload.trades : [];
  if (status) {
    const feeds = (payload?.sources?.feeds || []).map((f) => f.name).filter(Boolean).join(" + ");
    const stamp = payload?.fetched_at ? new Date(payload.fetched_at).toLocaleString() : "—";
    status.textContent = payload?.ok
      ? `${payload.count || trades.length} filings · ${feeds || "House Clerk"} · updated ${stamp}. ${payload.note || ""}`
      : payload?.error || "Could not load Pelosi disclosures";
  }
  if (!trades.length) {
    body.innerHTML = `<tr><td colspan="7" class="empty">No Pelosi disclosures loaded</td></tr>`;
    return;
  }
  body.innerHTML = trades
    .map((t) => {
      const href = String(t.source_link || "");
      const safeHref = href.startsWith("https://disclosures-clerk.house.gov/")
        ? href
        : "";
      const link = safeHref
        ? `<a href="${escapeHtml(safeHref)}" target="_blank" rel="noopener noreferrer">PTR</a>`
        : "—";
      const sideClass = t.side === "buy" ? "gain" : t.side === "sell" ? "loss" : "";
      return `<tr>
        <td>${escapeHtml(t.disclosure_date || "—")}</td>
        <td>${escapeHtml(t.transaction_date || "—")}</td>
        <td>${escapeHtml(t.ticker || "—")}</td>
        <td class="${sideClass}">${escapeHtml(t.kind || t.side || "—")}</td>
        <td>${escapeHtml(t.asset || "—")}</td>
        <td>${escapeHtml(t.amount || "—")}</td>
        <td>${link}</td>
      </tr>`;
    })
    .join("");
}

async function loadPelosi() {
  try {
    const res = await fetch("/api/pelosi");
    const data = await res.json();
    if (Array.isArray(data.tickers) && data.tickers.length) {
      pelosiTickers = data.tickers;
    }
    renderPelosi(data);
    if (pelosiSelected()) applyPelosiBookNow();
  } catch (err) {
    renderPelosi({ ok: false, error: String(err), trades: [] });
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
  const method = bot.method === "day" ? "Day trading" : "Options";
  const stratLabel =
    Array.isArray(bot.strategies) && bot.strategies.length > 1
      ? `ensemble (${bot.strategies.length})`
      : bot.name || "momentum";
  const items = [
    ["Method", method],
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
  const epoch = selectionEpoch;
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

  if (Array.isArray(bot.options_choices) && bot.options_choices.length) {
    optionsChoices = bot.options_choices;
  }
  if (Array.isArray(bot.day_choices) && bot.day_choices.length) {
    dayChoices = bot.day_choices;
  }
  const method = bot.method === "day" ? "day" : "options";
  if (!methodSwitching && method !== currentMethod) {
    setTradeMethod(method, { silent: true });
    loadLastSim();
  } else {
    updateOpenHead(currentMethod);
    const metricsPanel = document.getElementById("metrics-panel");
    if (metricsPanel) metricsPanel.hidden = currentMethod === "day";
  }

  renderOpen(data.open_positions || []);
  renderClosed(data.closed_positions || []);
  renderFacts(data);
  syncUniverseFromBot(bot);
  loadPelosi();

  const choices =
    Array.isArray(bot.strategy_choices) && bot.strategy_choices.length
      ? bot.strategy_choices
      : currentMethod === "day"
        ? dayChoices
        : optionsChoices;
  const picks = document.getElementById("strategy-picks");
  const holdSelection = deskSelectionBusy || methodSwitching || epoch !== selectionEpoch;
  if (picks && choices.length && !holdSelection) {
    const needBuild =
      picks.children.length !== choices.length ||
      [...picks.querySelectorAll("input")].some((el, i) => el.value !== choices[i]?.id);
    if (needBuild) {
      renderStrategyPicks(choices, bot.strategies || [bot.name]);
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
    // Stamp each model chip with its compare return so MIDAS/etc. show %.
    lastStrategyReturns = {};
    compareRows.forEach((row) => {
      const ret = Number(row?.metrics?.total_return_pct);
      if (row?.id && Number.isFinite(ret)) lastStrategyReturns[row.id] = ret;
    });
  } else {
    setSimMode("ensemble");
    renderCompareTable([]);
    if (payload.strategy && Number.isFinite(Number(m.total_return_pct))) {
      lastStrategyReturns[payload.strategy] = Number(m.total_return_pct);
    }
    (payload.strategies || []).forEach((id) => {
      if (id && Number.isFinite(Number(m.total_return_pct))) {
        lastStrategyReturns[id] = Number(m.total_return_pct);
      }
    });
  }

  if (!Object.keys(m).length && !compareRows.length) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const modes = Array.isArray(payload.strategies) && payload.strategies.length
    ? payload.strategies
    : [payload.strategy || "momentum"];
  // Rebuild labels so return % appears on the model chips.
  // Last-sim models must not uncheck the live desk selection. An options
  // compare such as pelosi/midas does not match day_pelosi, which was
  // clearing every day checkbox including Nancy Pelosi copy.
  const choiceSource =
    currentMethod === "day"
      ? dayChoices.length
        ? dayChoices
        : [...document.querySelectorAll("#strategy-picks input")].map((el) => ({
            id: el.value,
            label: el.parentElement?.innerText || el.value,
          }))
      : optionsChoices.length
        ? optionsChoices
        : [...document.querySelectorAll("#strategy-picks input")].map((el) => ({
            id: el.value,
            label: el.parentElement?.innerText || el.value,
          }));
  const allowed = new Set(choiceSource.map((c) => c.id));
  const liveSelected = selectedStrategyIds().filter((id) => allowed.has(id));
  if (choiceSource.length && liveSelected.length) {
    renderStrategyPicks(choiceSource, liveSelected);
  }

  let stratLabel;
  if (isCompare) {
    const winnerRow = compareRows.find((r) => r.id === payload.winner) || compareRows[0];
    const winnerRet = winnerRow?.metrics?.total_return_pct;
    const winnerLabel = winnerRow?.label || payload.winner || "—";
    stratLabel = `compare ${compareRows.length} strategies · winner ${winnerLabel}${
      Number.isFinite(Number(winnerRet)) ? ` ${pct(winnerRet)}` : ""
    }`;
  } else {
    const retBit = Number.isFinite(Number(m.total_return_pct))
      ? ` ${pct(m.total_return_pct)}`
      : "";
    stratLabel =
      modes.length > 1
        ? `ensemble (${modes.length} models)${retBit}`
        : `${modes[0]}${retBit}`;
  }
  status.textContent = `${stratLabel} · ${payload.start || "—"} → ${payload.end || "—"} · ran ${
    payload.ran_at ? new Date(payload.ran_at).toLocaleString() : "earlier"
  }`;
  const dd = Number(m.max_drawdown_pct);
  const wr = Number(m.win_rate_pct);
  const cards = [
    ["Ending equity", money(m.ending_capital)],
    ["Total return", pct(m.total_return_pct)],
    ["CAGR", pct(m.cagr_pct)],
    ["Max drawdown", Number.isFinite(dd) ? `${dd.toFixed(2)}%` : "—"],
    ["Sharpe", Number.isFinite(Number(m.sharpe)) ? Number(m.sharpe).toFixed(2) : "—"],
    ["Trades", String(Math.round(m.trades || 0))],
    ["Win rate", Number.isFinite(wr) ? `${wr.toFixed(1)}%` : "—"],
  ];
  if (isCompare) {
    const w = compareRows[0];
    const wRet = w?.metrics?.total_return_pct;
    const wName = w?.label || payload.winner || "—";
    cards.unshift([
      "Winner",
      Number.isFinite(Number(wRet)) ? `${wName} (${pct(wRet)})` : wName,
    ]);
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
    if (!data.ok) return;
    if (data.method && data.method !== selectedMethod()) {
      const status = document.getElementById("sim-status");
      if (status) {
        status.textContent = pelosiSelected()
          ? `Nancy Pelosi copy selected · run a ${selectedMethod()} simulation for this desk`
          : `Last simulation was ${data.method}. Run again for this desk.`;
      }
      return;
    }
    renderSimMetrics(data);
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
  if (!compare) {
    await persistDeskSelection();
    if (pelosiSelected()) applyPelosiBookNow();
  }
  const symbols = [...universeSymbols];
  if (symbols.length < 2) {
    status.textContent = "Add at least 2 tickers in Tradable stocks";
    return;
  }
  if (universeDirty) {
    const saved = await saveUniverse(symbols);
    if (!saved) {
      status.textContent = "Save the ticker book before simulating";
      return;
    }
  }
  const method = selectedMethod();
  const label = compare
    ? `all ${strategies.length} strategies separately`
    : strategies.length > 1
      ? `ensemble (${strategies.length} models)`
      : strategies[0];
  btn.disabled = true;
  btn.textContent = "Simulating…";
  status.textContent = compare
    ? `Comparing ${strategies.length} ${method} strategies on ${symbols.length} tickers…`
    : `Running ${method} ${label} on ${symbols.length} tickers…`;
  try {
    const res = await fetch("/api/backtest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        start,
        end,
        strategies,
        symbols,
        compare,
        method,
        seed_chart: true,
      }),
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

async function switchTradeMethod(method) {
  const next = method === "day" ? "day" : "options";
  if (next === currentMethod && !methodSwitching) {
    setTradeMethod(next, { silent: true });
    await loadLastSim();
    return;
  }
  methodSwitching = true;
  setTradeMethod(next, { silent: true });
  const status = document.getElementById("sim-status");
  try {
    const res = await fetch("/api/method", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ method: next }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      if (status) status.textContent = data.error || "Could not switch trading method";
      return;
    }
    if (Array.isArray(data.strategy_choices)) {
      renderStrategyPicks(data.strategy_choices, data.strategies || []);
    }
    if (Array.isArray(data.symbols) && data.symbols.length) {
      renderUniverseChips(data.symbols);
      universeDirty = false;
      if ((data.strategies || []).some(isPelosiMode)) {
        pelosiTickers = data.symbols;
        setUniverseStatus(`Pelosi stocks selected automatically · ${data.symbols.length} tickers`);
      } else {
        setUniverseStatus(`${data.symbols.length} tickers active`);
      }
    }
    if (status) {
      status.textContent = (data.strategies || []).some(isPelosiMode)
        ? `Nancy Pelosi copy selected · ${next} desk is copying her disclosed stocks`
        : `${next === "day" ? "Day trading" : "Options"} desk selected`;
    }
    if (data.cycle_error && status) status.textContent = data.cycle_error;
    loadMetrics();
    await refresh();
    await loadLastSim();
  } catch (err) {
    if (status) status.textContent = String(err);
  } finally {
    methodSwitching = false;
  }
}

document.querySelectorAll('input[name="trade-method"]').forEach((el) => {
  el.addEventListener("change", () => {
    document.querySelectorAll('input[name="trade-method"]').forEach((radio) => {
      radio.closest("label")?.classList.toggle("on", radio.checked);
    });
    if (el.checked) switchTradeMethod(el.value);
  });
});
document.getElementById("universe-form")?.addEventListener("submit", (event) => {
  event.preventDefault();
  const input = document.getElementById("universe-input");
  addUniverseTicker(input?.value || "");
  if (input) input.value = "";
  input?.focus();
});
document.getElementById("universe-save")?.addEventListener("click", () => {
  saveUniverse(universeSymbols);
});
const metricsBtn = document.getElementById("refresh-metrics");
if (metricsBtn) metricsBtn.addEventListener("click", loadMetrics);

document.getElementById("auth-open")?.addEventListener("click", (event) => {
  event.preventDefault();
  openAuthDialog();
});
document.getElementById("auth-cancel")?.addEventListener("click", (event) => {
  event.preventDefault();
  const dlg = document.getElementById("auth-dialog");
  dlg?.close?.();
  dlg?.removeAttribute("open");
});
document.getElementById("auth-form")?.addEventListener("submit", (event) => {
  event.preventDefault();
  event.stopPropagation();
  submitAuth("login");
});
document.getElementById("auth-submit")?.addEventListener("click", (event) => {
  event.preventDefault();
  submitAuth("login");
});
document.getElementById("auth-register")?.addEventListener("click", (event) => {
  event.preventDefault();
  submitAuth("register");
});
document.getElementById("auth-logout")?.addEventListener("click", () => {
  logout();
});
document.getElementById("refresh-logs")?.addEventListener("click", () => {
  loadLogs();
});

refreshAuth();
refresh().then(() => loadLastSim());
loadMetrics();
loadPelosi();
setInterval(refresh, 15000);
