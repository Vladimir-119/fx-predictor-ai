const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const vm = require("node:vm");
const source = readFileSync(resolve(__dirname, "../src/terminal/terminal.js"), "utf8");
const helpers = vm.runInNewContext(
  source.slice(source.indexOf("function forecastForChart("), source.indexOf("async function loadRateChart("))
    + "; ({forecastForChart, drawRateChart, signedPercent})",
  { window: { devicePixelRatio: 1 } },
);
const points = [{ date: "2026-12-02", value: .98 }, { date: "2026-12-04", value: 1 }];
const entry = { status: "ready", forecast: { as_of: "2026-12-04", forecast_date: "2026-12-07", last_rate: 1, predicted_rate: 1.1 } };

test("only an aligned, future forecast is connected to published observations", () => {
  assert.equal(helpers.forecastForChart(entry, points).date, "2026-12-07");
  assert.equal(helpers.forecastForChart({ ...entry, status: "stale" }, points), null);
  for (const change of [{ as_of: "2026-12-03" }, { forecast_date: "2026-12-04" }, { last_rate: 1.01 }]) {
    assert.equal(helpers.forecastForChart({ ...entry, forecast: { ...entry.forecast, ...change } }, points), null);
  }
  assert.equal(helpers.forecastForChart(entry, []), null);
});

function canvas() {
  let dash = [], path = [];
  const strokes = [], labels = [];
  const ctx = {
    scale() {}, beginPath() { path = []; },
    moveTo(x, y) { path.push({ x, y }); }, lineTo(x, y) { path.push({ x, y }); },
    stroke() { strokes.push({ dash: Array.from(dash), path: Array.from(path), color: this.strokeStyle }); },
    setLineDash(value) { dash = value; }, arc() {}, fill() {},
    fillText(text) { labels.push(text); },
  };
  return { getBoundingClientRect: () => ({ width: 400, height: 180 }), getContext: () => ctx, strokes, labels };
}

test("forecast extends both axes and is the only dashed segment", () => {
  const plot = canvas();
  helpers.drawRateChart(plot, points, helpers.forecastForChart(entry, points));
  const dashed = plot.strokes.filter(stroke => stroke.dash.length);
  assert.equal(dashed.length, 1);
  assert.deepEqual(dashed[0].dash, [6, 4]);
  assert.equal(dashed[0].color, "#81d8a2");
  assert.ok(dashed[0].path[0].x < dashed[0].path[1].x);
  assert.equal(dashed[0].path[1].x, 388);
  assert.ok(dashed[0].path[1].y >= 13 && dashed[0].path[1].y <= 155);
  assert.ok(plot.labels.includes("07"));
});

test("falling forecasts use red and unavailable forecasts leave only the history", () => {
  const plot = canvas();
  helpers.drawRateChart(plot, points, { date: "2026-12-07", value: .9 });
  assert.equal(plot.strokes.find(stroke => stroke.dash.length).color, "#ffa298");
  const history = canvas();
  helpers.drawRateChart(history, points, null);
  assert.equal(history.strokes.filter(stroke => stroke.dash.length).length, 0);
});

test("small predicted changes do not become misleading signed zero percentages", () => {
  assert.equal(helpers.signedPercent(-.001), "−<0.01%");
  assert.equal(helpers.signedPercent(0), "0.00%");
});
