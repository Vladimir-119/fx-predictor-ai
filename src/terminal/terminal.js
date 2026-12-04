const byId = (id) => document.getElementById(id);
const post = (body) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

const forecastEntries = new Map();
let refreshing = false;

async function request(path, options, timeoutMs = 15000) {
  const response = await fetch(path, { ...options, cache: "no-store", signal: AbortSignal.timeout(timeoutMs) });
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(typeof data.detail === "string" ? data.detail : "Request failed.");
    error.status = response.status;
    error.retryAfter = response.headers.get("Retry-After");
    throw error;
  }
  return data;
}

function showRate(quote, rate, date, previousDate) {
  const row = byId(`row-${quote}`);
  const value = row.querySelector(".rate");
  value.textContent = rate.value.toFixed(4);
  value.title = date;
  const change = row.querySelector(".change");
  const percent = rate.change_pct;
  change.classList.remove("up", "down");
  if (percent == null) {
    change.textContent = "—";
    change.removeAttribute("title");
    return;
  }
  const positive = percent > 0;
  const label = percent === 0
    ? "0.00%"
    : `${positive ? "▲ +" : "▼ −"}${Math.abs(percent) < .01 ? "<0.01" : Math.abs(percent).toFixed(2)}%`;
  change.textContent = label;
  change.classList.toggle("up", positive);
  change.classList.toggle("down", percent < 0);
  change.title = `Compared with ${previousDate}`;
}

async function refreshRates() {
  if (refreshing) return;
  refreshing = true;
  const button = byId("refresh");
  const status = byId("quote-status");
  button.disabled = true;
  status.classList.remove("warning");
  status.textContent = "Refreshing reference rates…";

  try {
    const data = await request("/api/v1/rates");
    for (const quote of ["EUR", "JPY", "GBP", "CNY"]) {
      const rate = data.rates.find((item) => item.quote === quote);
      if (rate) {
        showRate(quote, rate, data.rate_date, data.previous_date);
      } else {
        const row = byId(`row-${quote}`);
        row.querySelector(".rate").textContent = "—";
        const change = row.querySelector(".change");
        change.textContent = "—";
        change.classList.remove("up", "down");
        change.removeAttribute("title");
      }
    }
    const compared = data.previous_date ? ` · Previous ${data.previous_date}` : "";
    status.textContent = `ECB ${data.rate_date}${compared}${data.stale ? " · Stale" : ""}`;
    status.classList.toggle("warning", data.stale);
    const expected = data.next_publication_at && new Date(data.next_publication_at);
    const publication = byId("publication-status");
    if (expected) {
      const stamp = new Intl.DateTimeFormat("en-GB", {
        dateStyle: "medium", timeStyle: "short", timeZone: "Europe/Moscow",
      }).format(expected);
      publication.textContent = `${expected > new Date() ? "Next ECB publication" : "Awaiting ECB publication"}: around ${stamp} MSK. Auto-check every 2 min.`;
    } else {
      publication.textContent = "Auto-check every 2 min while this page is visible.";
    }
  } catch {
    status.textContent = "ECB update unavailable";
    status.classList.add("warning");
  } finally {
    try {
      await refreshForecasts();
      if (openChart) await loadRateChart(openChart);
    } finally {
      button.disabled = false;
      refreshing = false;
    }
  }
}

async function refreshForecasts() {
  const detail = byId("forecast-detail");
  try {
    const data = await request("/api/v1/forecasts");
    const descriptions = [];
    const targets = new Set();
    const origins = new Set();
    let pending = 0;
    let stale = 0;
    forecastEntries.clear();
    for (const entry of data.forecasts) {
      forecastEntries.set(entry.quote, entry);
      const row = byId(`row-${entry.quote}`);
      const value = row.querySelector(".forecast");
      const signal = row.querySelector(".forecast-signal");
      signal.classList.remove("up", "down", "warning");
      const result = entry.forecast;
      if (!result) {
        value.textContent = "—";
        value.removeAttribute("title");
        signal.textContent = "Pending";
        pending += 1;
        continue;
      }
      targets.add(result.forecast_date);
      origins.add(result.as_of);
      if (entry.status === "stale") stale += 1;
      value.textContent = result.predicted_rate.toFixed(4);
      value.title = `For ${result.forecast_date} · Based on ECB ${result.as_of}`;
      const label = entry.status === "stale" ? "Awaiting update"
        : result.quality === "baseline" ? "Simple estimate"
        : result.direction === "up" ? "▲ Up"
        : result.direction === "down" ? "▼ Down" : "Weak signal";
      signal.textContent = label;
      if (entry.status === "ready" && result.quality !== "baseline") {
        signal.classList.toggle("up", result.direction === "up");
        signal.classList.toggle("down", result.direction === "down");
      }
      signal.classList.toggle("warning", entry.status === "stale");
      const probability = document.createElement("span");
      probability.className = "forecast-probability";
      probability.textContent = `Rise chance ${(result.probability_up * 100).toFixed(0)}%`;
      if (entry.status === "ready") signal.append(probability);
      const item = document.createElement("li");
      item.textContent = `${result.pair} · For ${result.forecast_date} · Estimated 80% range ${result.lower_rate.toFixed(4)}–${result.upper_rate.toFixed(4)} · ${result.model.family} v${result.model.version} · Generated ${new Date(result.created_at).toLocaleString()} · ${label}`;
      descriptions.push(item);
    }
    byId("forecast-models").replaceChildren(...descriptions);
    detail.textContent = stale
      ? `${stale} forecast(s) await updated ECB data. Check saved dates below.`
      : targets.size === 1 && origins.size === 1
      ? `Forecast for ${[...targets][0]} · Based on ECB ${[...origins][0]}${pending ? ` · ${pending} pending` : ""}`
      : pending === data.forecasts.length ? "Forecasts are being prepared in the background."
      : "Forecasts are updating. Check dates in Forecast details.";
  } catch {
    forecastEntries.clear();
    detail.textContent = "Saved forecasts unavailable. Refresh to try again.";
  }
}

const briefStatus = byId("brief-status");
const save = byId("save-brief");
let brief = null;
const questionInput = byId("question");
for (const example of document.querySelectorAll(".brief-examples button")) {
  example.addEventListener("click", () => {
    questionInput.value = example.dataset.question;
    questionInput.focus();
  });
}

function briefLine(text, sources) {
  const paragraph = document.createElement("p");
  for (const piece of text.split(/(\[\d+\])/)) {
    const ref = /^\[(\d+)\]$/.exec(piece);
    const source = ref && sources[Number(ref[1]) - 1];
    if (!source) {
      paragraph.append(piece);
      continue;
    }
    const link = document.createElement("a");
    link.href = source.url;
    link.title = source.title;
    link.textContent = piece;
    paragraph.append(link);
  }
  return paragraph;
}

byId("brief-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const ask = event.submitter;
  ask.disabled = true;
  save.disabled = true;
  brief = null;
  byId("brief-output").hidden = true;
  briefStatus.textContent = "Checking sources…";
  try {
    const question = questionInput.value.trim();
    brief = await request("/api/v1/market-brief", post({ question }), 60000);
    byId("brief-text").replaceChildren(...briefLine(brief.lead || brief.summary, brief.sources).childNodes);
    byId("brief-sections").replaceChildren(...(brief.sections || []).map((part) => {
      const group = document.createElement("div");
      group.className = "brief-section";
      const heading = document.createElement("h3");
      heading.textContent = part.title;
      group.append(heading, ...part.lines.map((line) => briefLine(line, brief.sources)));
      return group;
    }));
    byId("brief-sources").replaceChildren(...brief.sources.map((source) => {
      const item = document.createElement("li");
      const link = document.createElement("a");
      link.href = source.url;
      link.textContent = source.title;
      item.append(`${source.kind === "news" ? "News · " : "Official · "}${source.publisher} · ${source.date} · `, link);
      return item;
    }));
    byId("brief-source-count").textContent = `Sources (${brief.sources.length})`;
    byId("brief-source-panel").open = false;
    byId("brief-source-panel").hidden = brief.sources.length === 0;
    const activity = brief.activity || [];
    const toolLabels = {
      get_exchange_rates: "ECB reference rates",
      search_central_bank_publications: "Central-bank publications",
      search_market_news: "News search",
    };
    byId("brief-research").replaceChildren(...activity.map((step) => {
      const item = document.createElement("li");
      const query = JSON.parse(step.query || "{}");
      const terms = query.query || [query.bank, query.topic, ...(query.quotes || [])].filter(Boolean).join(" · ");
      item.textContent = `${toolLabels[step.tool] || "Tool"}${terms ? ` · ${terms}` : ""} · ${step.status} · ${step.sources} source(s)`;
      return item;
    }));
    byId("brief-research-count").textContent = `Research (${activity.length})`;
    byId("brief-research-panel").hidden = activity.length === 0;
    byId("brief-research-panel").open = false;
    byId("brief-output").hidden = false;
    briefStatus.textContent = "";
    save.disabled = brief.status !== "answer";
  } catch (error) {
    briefStatus.textContent = error.status === 429 && error.retryAfter
      ? `Market Brief is busy. Try again in ${error.retryAfter} sec.`
      : error.message;
  } finally {
    ask.disabled = false;
  }
});

save.addEventListener("click", async () => {
  const current = brief;
  save.disabled = true;
  briefStatus.textContent = "Saving…";
  try {
    const saved = await request("/api/v1/market-brief/saved", post(current));
    if (brief === current) briefStatus.textContent = `Saved brief ${saved.id}`;
  } catch (error) {
    if (brief === current) {
      briefStatus.textContent = error.message;
      save.disabled = false;
    }
  }
});

function forecastForChart(entry, points) {
  const last = points.at(-1);
  const result = entry?.forecast;
  if (entry?.status !== "ready" || !last || !result || result.as_of !== last.date
    || result.forecast_date <= last.date
    || Math.abs(result.last_rate - last.value) > Math.abs(last.value) * 1e-10) return null;
  return { date: result.forecast_date, value: result.predicted_rate };
}

function rateColor(change) {
  return change > 0 ? "#81d8a2" : change < 0 ? "#ffa298" : "#a7b6ba";
}

function signedPercent(value) {
  if (value === 0) return "0.00%";
  return `${value > 0 ? "+" : "−"}${Math.abs(value) < .01 ? "<0.01" : Math.abs(value).toFixed(2)}%`;
}

function drawRateChart(canvas, points, forecast) {
  const { width, height } = canvas.getBoundingClientRect();
  if (!width || !height || !points.length) return;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  const left = 64;
  const right = width - 12;
  const top = 13;
  const bottom = height - 25;
  const plotted = forecast ? [...points, forecast] : points;
  const values = plotted.map((point) => point.value);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const padding = (max - min || max * .002) * .15;
  const low = min - padding;
  const high = max + padding;
  const start = Date.parse(points[0].date);
  const finish = Date.parse(plotted.at(-1).date);
  const x = (point) => finish === start ? (left + right) / 2
    : left + (Date.parse(point.date) - start) / (finish - start) * (right - left);
  const y = (value) => bottom - (value - low) / (high - low) * (bottom - top);
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillStyle = "#a7b6ba";
  ctx.strokeStyle = "#273136";
  ctx.textAlign = "right";
  for (let i = 0; i <= 3; i += 1) {
    const value = low + (high - low) * i / 3;
    const level = y(value);
    ctx.beginPath();
    ctx.moveTo(left, level);
    ctx.lineTo(right, level);
    ctx.stroke();
    ctx.fillText(value.toFixed(4), left - 6, level + 4);
  }
  ctx.textAlign = "center";
  ctx.strokeStyle = "#1c272b";
  for (const point of plotted) {
    const column = x(point);
    ctx.beginPath();
    ctx.moveTo(column, top);
    ctx.lineTo(column, bottom);
    ctx.stroke();
    ctx.fillText(point.date.slice(8), column, height - 5);
  }

  const last = points.at(-1);
  const color = rateColor(last.value - points[0].value);
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x(points[0]), y(points[0].value));
  for (const point of points.slice(1)) ctx.lineTo(x(point), y(point.value));
  ctx.stroke();
  for (const point of points) {
    ctx.beginPath();
    ctx.arc(x(point), y(point.value), point === last ? 3 : 2, 0, Math.PI * 2);
    ctx.fill();
  }
  if (forecast) {
    ctx.strokeStyle = rateColor(forecast.value - last.value);
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(x(last), y(last.value));
    ctx.lineTo(x(forecast), y(forecast.value));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.arc(x(forecast), y(forecast.value), 3, 0, Math.PI * 2);
    ctx.fillStyle = "#070a0b";
    ctx.fill();
    ctx.stroke();
  }
}

async function loadRateChart(current) {
  const requestId = (current.requestId || 0) + 1;
  current.requestId = requestId;
  try {
    const { points } = await request(`/api/v1/rates/${current.button.dataset.quote}/history`);
    if (openChart !== current || current.requestId !== requestId) return;
    current.observer?.disconnect();
    current.canvas.hidden = true;
    if (!points.length) {
      current.summary.textContent = "No ECB observations in the last 10 days.";
      current.legend.textContent = "";
      return;
    }
    const first = points[0];
    const last = points.at(-1);
    const entry = forecastEntries.get(current.button.dataset.quote);
    const forecast = forecastForChart(entry, points);
    const change = (last.value / first.value - 1) * 100;
    const period = first.date === last.date ? first.date : `${first.date} → ${last.date}`;
    current.summary.textContent = `${current.button.textContent} · ${period} · ${signedPercent(change)}`;
    if (forecast) {
      const move = (forecast.value / last.value - 1) * 100;
      current.summary.textContent += ` · Forecast ${forecast.date}: ${forecast.value.toFixed(4)} (${signedPercent(move)})`;
    }
    current.legend.textContent = forecast
      ? `Solid: ECB observations · Dashed: ${entry.forecast.quality === "baseline" ? "simple estimate" : "forecast"}`
      : "Solid: ECB observations · Forecast awaiting current data.";
    current.canvas.setAttribute("aria-label", current.summary.textContent + ". " + current.legend.textContent);
    current.canvas.hidden = false;
    current.observer = new ResizeObserver(() => drawRateChart(current.canvas, points, forecast));
    current.observer.observe(current.canvas);
  } catch (error) {
    if (openChart === current && current.requestId === requestId) {
      current.canvas.hidden = true;
      current.summary.textContent = error.message;
      current.legend.textContent = "";
    }
  }
}

let openChart;
for (const button of document.querySelectorAll(".pair-chart")) {
  button.addEventListener("click", async () => {
    const same = openChart?.button === button;
    if (openChart) {
      openChart.button.setAttribute("aria-expanded", "false");
      openChart.button.removeAttribute("aria-controls");
      openChart.observer?.disconnect();
      openChart.row.remove();
      openChart = undefined;
    }
    if (same) return;
    const row = document.createElement("tr");
    row.id = "pair-history";
    const cell = row.insertCell();
    cell.colSpan = 5;
    cell.className = "chart-cell";
    const panel = document.createElement("div");
    panel.className = "chart-panel";
    const summary = document.createElement("p");
    summary.className = "chart-summary";
    summary.setAttribute("role", "status");
    summary.textContent = "Loading ECB rate history…";
    const canvas = document.createElement("canvas");
    canvas.hidden = true;
    canvas.setAttribute("role", "img");
    const legend = document.createElement("p");
    legend.className = "chart-legend";
    panel.append(summary, canvas, legend);
    cell.append(panel);
    button.closest("tr").after(row);
    button.setAttribute("aria-expanded", "true");
    button.setAttribute("aria-controls", row.id);
    const current = { button, row, summary, canvas, legend };
    openChart = current;
    await loadRateChart(current);
  });
}

byId("refresh").addEventListener("click", refreshRates);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) refreshRates();
});
setInterval(() => {
  if (!document.hidden) refreshRates();
}, 120000);
refreshRates();
