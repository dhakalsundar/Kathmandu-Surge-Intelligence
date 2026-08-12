const COLOR = {
  accent: "#35c9a0",
  accent2: "#f7b955",
  accent3: "#5fb0ff",
  text: "#edf2f7",
  muted: "#9da8ba",
  grid: "rgba(168, 184, 204, 0.16)",
  danger: "#ff6b6b",
};

Chart.defaults.color = COLOR.muted;
Chart.defaults.borderColor = COLOR.grid;
Chart.defaults.font.family = "Manrope, sans-serif";

const state = {
  records: [],
  defaults: null,
  allowed: null,
  overview: null,
  modelMetrics: null,
  about: null,
  charts: {},
};

function money(value) {
  return Number(value).toFixed(2);
}

function number(value, digits = 2) {
  return Number(value).toFixed(digits);
}

function destroyChart(key) {
  if (state.charts[key]) {
    state.charts[key].destroy();
  }
}

function createChart(key, config) {
  destroyChart(key);
  const ctx = document.getElementById(key);
  state.charts[key] = new Chart(ctx, config);
}

function api(url, options) {
  return fetch(url, options).then(async (response) => {
    const body = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail = body.detail ? JSON.stringify(body.detail) : `Request failed (${response.status})`;
      throw new Error(detail);
    }
    return body;
  });
}

function groupBy(records, keyFn, aggregateFn) {
  const groups = new Map();
  records.forEach((record) => {
    const key = keyFn(record);
    const bucket = groups.get(key) || [];
    bucket.push(record);
    groups.set(key, bucket);
  });
  return Array.from(groups.entries()).map(([key, bucket]) => aggregateFn(key, bucket));
}

function mean(values) {
  if (!values.length) return 0;
  return values.reduce((sum, value) => sum + Number(value), 0) / values.length;
}

function sum(values) {
  return values.reduce((total, value) => total + Number(value), 0);
}

function histogram(values, bins = 12) {
  if (!values.length) return { labels: [], counts: [] };
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const step = span / bins;
  const counts = Array.from({ length: bins }, () => 0);
  values.forEach((value) => {
    const index = Math.min(bins - 1, Math.floor((value - min) / step));
    counts[index] += 1;
  });
  const labels = Array.from({ length: bins }, (_, index) => `${(min + step * index).toFixed(1)}-${(min + step * (index + 1)).toFixed(1)}`);
  return { labels, counts };
}

function scatterPoints(records, xKey, yKey) {
  return records.map((record) => ({ x: Number(record[xKey]), y: Number(record[yKey]) }));
}

function setNav(pageName) {
  document.querySelectorAll(".nav-item").forEach((button) => {
    button.classList.toggle("active", button.dataset.page === pageName);
  });
  document.querySelectorAll(".page").forEach((section) => {
    section.classList.toggle("is-active", section.dataset.page === pageName);
  });
}

function bindNavigation() {
  document.querySelectorAll(".nav-item").forEach((button) => {
    button.addEventListener("click", () => setNav(button.dataset.page));
  });
}

function populateSelect(element, options, placeholder) {
  element.innerHTML = `<option value="">${placeholder}</option>`;
  options.forEach((value) => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    element.appendChild(option);
  });
}

function populateFormDefaults() {
  const defaults = state.defaults.defaults;
  document.getElementById("trip-datetime").value = defaults.trip_datetime;
  document.getElementById("pickup-area").value = defaults.pickup_area;
  document.getElementById("dropoff-area").value = defaults.dropoff_area;
  document.getElementById("distance-km").value = defaults.distance_km;
  document.getElementById("weather").value = defaults.weather;
  document.getElementById("traffic-level").value = defaults.traffic_level;
  document.getElementById("estimated-demand").value = defaults.estimated_demand;
  document.getElementById("estimated-supply").value = defaults.estimated_supply;
  document.getElementById("is-festival").checked = Boolean(defaults.is_festival);
}

function calculateRatio() {
  const demand = Number(document.getElementById("estimated-demand").value || 0);
  const supply = Number(document.getElementById("estimated-supply").value || 0);
  const ratio = demand / Math.max(supply, 1);
  document.getElementById("auto-ratio").textContent = `${money(ratio)}×`;
}

function buildDailySeries(records) {
  const grouped = groupBy(
    records,
    (record) => record.date,
    (date, bucket) => ({
      label: date,
      demand: mean(bucket.map((row) => row.estimated_demand)),
      supply: mean(bucket.map((row) => row.estimated_supply)),
      surge: mean(bucket.map((row) => row.surge_multiplier)),
    }),
  );
  return grouped.sort((a, b) => a.label.localeCompare(b.label));
}

function buildHourlySeries(records) {
  return Array.from({ length: 24 }, (_, hour) => {
    const bucket = records.filter((record) => Number(record.hour) === hour);
    return {
      hour,
      demand: mean(bucket.map((row) => row.estimated_demand)),
      supply: mean(bucket.map((row) => row.estimated_supply)),
      surge: mean(bucket.map((row) => row.surge_multiplier)),
    };
  });
}

function buildDayOfWeekSeries(records) {
  const order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
  return order.map((day) => {
    const bucket = records.filter((record) => record.day_of_week === day);
    return {
      day,
      demand: mean(bucket.map((row) => row.estimated_demand)),
      surge: mean(bucket.map((row) => row.surge_multiplier)),
    };
  });
}

function buildAreaSummary(records) {
  return groupBy(
    records,
    (record) => record.pickup_area,
    (area, bucket) => ({
      area,
      rides: bucket.length,
      demand: mean(bucket.map((row) => row.estimated_demand)),
      supply: mean(bucket.map((row) => row.estimated_supply)),
      surge: mean(bucket.map((row) => row.surge_multiplier)),
    }),
  ).sort((a, b) => b.demand - a.demand);
}

function buildRouteSummary(records) {
  return groupBy(
    records,
    (record) => record.route_label,
    (route, bucket) => ({
      route,
      rides: bucket.length,
      demand: mean(bucket.map((row) => row.estimated_demand)),
      supply: mean(bucket.map((row) => row.estimated_supply)),
      surge: mean(bucket.map((row) => row.surge_multiplier)),
    }),
  ).sort((a, b) => b.rides - a.rides);
}

function filteredRecords() {
  const area = document.getElementById("demand-filter-area")?.value || "all";
  const weather = document.getElementById("demand-filter-weather")?.value || "all";
  return state.records.filter((record) => {
    const areaMatch = area === "all" || record.pickup_area === area;
    const weatherMatch = weather === "all" || record.weather === weather;
    return areaMatch && weatherMatch;
  });
}

function renderDashboard(records) {
  const daily = buildDailySeries(records);
  const hourly = buildHourlySeries(records);
  const areas = buildAreaSummary(records).slice(0, 10);

  createChart("chart-demand-trend", {
    type: "line",
    data: {
      labels: daily.map((item) => item.label),
      datasets: [{ label: "Avg demand", data: daily.map((item) => item.demand), borderColor: COLOR.accent, backgroundColor: COLOR.accent, tension: 0.28, fill: false }],
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { ticks: { maxRotation: 60, minRotation: 45 } } } },
  });

  createChart("chart-surge-trend", {
    type: "line",
    data: {
      labels: daily.map((item) => item.label),
      datasets: [{ label: "Avg surge", data: daily.map((item) => item.surge), borderColor: COLOR.accent2, backgroundColor: COLOR.accent2, tension: 0.28, fill: false }],
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { ticks: { maxRotation: 60, minRotation: 45 } } } },
  });

  createChart("chart-demand-vs-supply", {
    type: "scatter",
    data: {
      datasets: [{ label: "Daily avg", data: daily.map((item) => ({ x: item.demand, y: item.supply })), backgroundColor: COLOR.accent3, pointRadius: 4 }],
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: "Average demand" } }, y: { title: { display: true, text: "Average supply" } } } },
  });

  createChart("chart-top-areas", {
    type: "bar",
    data: {
      labels: areas.map((item) => item.area),
      datasets: [{ label: "Avg demand", data: areas.map((item) => item.demand), backgroundColor: COLOR.accent, borderRadius: 8 }],
    },
    options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });
}

function renderDemandAnalytics(records) {
  const hourly = buildHourlySeries(records);
  const daySeries = buildDayOfWeekSeries(records);
  const demandHistogram = histogram(records.map((record) => Number(record.estimated_demand)));
  const supplyHistogram = histogram(records.map((record) => Number(record.estimated_supply)));

  createChart("chart-demand-hour", {
    type: "bar",
    data: { labels: hourly.map((item) => item.hour), datasets: [{ label: "Avg demand", data: hourly.map((item) => item.demand), backgroundColor: COLOR.accent, borderRadius: 6 }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: "Hour" } } } },
  });

  createChart("chart-demand-day", {
    type: "bar",
    data: { labels: daySeries.map((item) => item.day), datasets: [{ label: "Avg demand", data: daySeries.map((item) => item.demand), backgroundColor: COLOR.accent3, borderRadius: 6 }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  createChart("chart-demand-distribution", {
    type: "bar",
    data: { labels: demandHistogram.labels, datasets: [{ label: "Count", data: demandHistogram.counts, backgroundColor: COLOR.accent2, borderRadius: 4 }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  createChart("chart-driver-availability", {
    type: "line",
    data: { labels: hourly.map((item) => item.hour), datasets: [{ label: "Avg supply", data: hourly.map((item) => item.supply), borderColor: COLOR.accent2, backgroundColor: COLOR.accent2, tension: 0.25, fill: false }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  createChart("chart-demand-supply", {
    type: "scatter",
    data: { datasets: [{ label: "Hour averages", data: hourly.map((item) => ({ x: item.demand, y: item.supply })), backgroundColor: COLOR.accent, pointRadius: 5 }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: "Demand" } }, y: { title: { display: true, text: "Supply" } } } },
  });

  state.demandSupplyHistogram = supplyHistogram;
}

function renderSurgeAnalytics(records) {
  const hourly = buildHourlySeries(records);
  const daySeries = buildDayOfWeekSeries(records);
  const surgeHistogram = histogram(records.map((record) => Number(record.surge_multiplier)));

  createChart("chart-surge-hour", {
    type: "bar",
    data: { labels: hourly.map((item) => item.hour), datasets: [{ label: "Avg surge", data: hourly.map((item) => item.surge), backgroundColor: COLOR.accent, borderRadius: 6 }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  createChart("chart-surge-day", {
    type: "bar",
    data: { labels: daySeries.map((item) => item.day), datasets: [{ label: "Avg surge", data: daySeries.map((item) => item.surge), backgroundColor: COLOR.accent3, borderRadius: 6 }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  createChart("chart-surge-distribution", {
    type: "bar",
    data: { labels: surgeHistogram.labels, datasets: [{ label: "Count", data: surgeHistogram.counts, backgroundColor: COLOR.accent2, borderRadius: 4 }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  const areaSummary = buildAreaSummary(records).slice(0, 10);
  createChart("chart-surge-location", {
    type: "bar",
    data: { labels: areaSummary.map((item) => item.area), datasets: [{ label: "Avg surge", data: areaSummary.map((item) => item.surge), backgroundColor: COLOR.accent, borderRadius: 6 }] },
    options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  createChart("chart-demand-surge", {
    type: "scatter",
    data: { datasets: [{ label: "Hour averages", data: hourly.map((item) => ({ x: item.demand, y: item.surge })), backgroundColor: COLOR.accent3, pointRadius: 5 }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: "Demand" } }, y: { title: { display: true, text: "Surge" } } } },
  });

  createChart("chart-supply-surge", {
    type: "scatter",
    data: { datasets: [{ label: "Hour averages", data: hourly.map((item) => ({ x: item.supply, y: item.surge })), backgroundColor: COLOR.accent, pointRadius: 5 }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: "Supply" } }, y: { title: { display: true, text: "Surge" } } } },
  });

  createChart("chart-ratio-surge", {
    type: "scatter",
    data: { datasets: [{ label: "Hour averages", data: hourly.map((item) => ({ x: item.demand / Math.max(item.supply, 1), y: item.surge })), backgroundColor: COLOR.accent2, pointRadius: 5 }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: "Demand / supply ratio" } }, y: { title: { display: true, text: "Surge" } } } },
  });
}

function renderMapPage(records) {
  const areaSummary = buildAreaSummary(records);
  const routes = buildRouteSummary(records);

  createChart("chart-map-hotspots", {
    type: "bar",
    data: { labels: areaSummary.slice(0, 12).map((item) => item.area), datasets: [{ label: "Avg demand", data: areaSummary.slice(0, 12).map((item) => item.demand), backgroundColor: COLOR.accent, borderRadius: 7 }] },
    options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  createChart("chart-map-routes", {
    type: "bar",
    data: { labels: routes.slice(0, 12).map((item) => item.route), datasets: [{ label: "Trips", data: routes.slice(0, 12).map((item) => item.rides), backgroundColor: COLOR.accent2, borderRadius: 7 }] },
    options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  const heatboard = document.getElementById("area-heatboard");
  heatboard.innerHTML = areaSummary.slice(0, 15).map((item) => {
    const intensity = Math.min(1, item.surge / 3.5);
    return `
      <div class="heat-card" style="border-color: rgba(53, 201, 160, ${0.15 + intensity * 0.4}); background: linear-gradient(180deg, rgba(53, 201, 160, ${0.04 + intensity * 0.12}), rgba(255,255,255,0.03));">
        <div class="name">${item.area}</div>
        <div class="meta">Trips: <strong>${item.rides}</strong></div>
        <div class="meta">Avg demand: <strong>${number(item.demand)}</strong></div>
        <div class="meta">Avg supply: <strong>${number(item.supply)}</strong></div>
        <div class="meta">Avg surge: <strong>${number(item.surge)}×</strong></div>
      </div>
    `;
  }).join("");
}

function renderPerformance() {
  const comparison = state.modelMetrics.comparison;
  const rows = comparison.map((row) => {
    return `<tr><td>${row.model.replace(/_/g, " ")}</td><td>${number(row.validation_mae)}</td><td>${number(row.validation_rmse)}</td><td>${number(row.validation_r2, 4)}</td><td>${number(row.test_mae)}</td><td>${number(row.test_rmse)}</td><td>${number(row.test_r2, 4)}</td></tr>`;
  }).join("");
  document.getElementById("comparison-table").innerHTML = rows;

  createChart("chart-model-comparison", {
    type: "bar",
    data: {
      labels: comparison.map((row) => row.model.replace(/_/g, " ")),
      datasets: [
        { label: "Validation RMSE", data: comparison.map((row) => row.validation_rmse), backgroundColor: COLOR.accent, borderRadius: 6 },
        { label: "Validation MAE", data: comparison.map((row) => row.validation_mae), backgroundColor: COLOR.accent2, borderRadius: 6 },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: "top" } } },
  });

  createChart("chart-actual-vs-predicted", {
    type: "scatter",
    data: { datasets: [{ label: "Test rows", data: state.modelMetrics.actual_vs_predicted.map((row) => ({ x: row.actual, y: row.predicted })), backgroundColor: COLOR.accent3, pointRadius: 3 }] },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { title: { display: true, text: "Actual surge" } }, y: { title: { display: true, text: "Predicted surge" } } },
    },
  });

  createChart("chart-residuals", {
    type: "bar",
    data: (() => {
      const hist = histogram(state.modelMetrics.residuals, 18);
      return { labels: hist.labels, datasets: [{ label: "Residual count", data: hist.counts, backgroundColor: COLOR.danger, borderRadius: 4 }] };
    })(),
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  createChart("chart-feature-importance", {
    type: "bar",
    data: {
      labels: state.modelMetrics.feature_importance.map((item) => item.feature),
      datasets: [{ label: "Permutation importance", data: state.modelMetrics.feature_importance.map((item) => item.importance), backgroundColor: COLOR.accent, borderRadius: 6 }],
    },
    options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });
}

function renderAbout() {
  document.getElementById("about-what").textContent = state.about.what_the_model_predicts;
  document.getElementById("about-limitations").innerHTML = state.about.limitations.map((item) => `<li>${item}</li>`).join("");
  const featurePills = document.getElementById("about-features");
  featurePills.innerHTML = state.about.features_used.map((item) => `<span class="pill">${item}</span>`).join("");
}

function updateHeaderMeta() {
  document.getElementById("chip-dataset").textContent = `Dataset: ${state.overview.dataset_name}`;
  document.getElementById("chip-model").textContent = `Best model: ${state.modelMetrics.best_model_name}`;
  document.getElementById("sidebar-model-status").textContent = state.modelMetrics.best_model_name;
  document.getElementById("sidebar-model-meta").textContent = `${state.modelMetrics.test_metrics.r2.toFixed(4)} R² on the held-out test set`;
}

function updateKpis() {
  document.getElementById("kpi-total-rides").textContent = state.overview.total_rides.toLocaleString();
  document.getElementById("kpi-avg-demand").textContent = number(state.overview.avg_demand);
  document.getElementById("kpi-avg-supply").textContent = number(state.overview.avg_supply);
  document.getElementById("kpi-avg-surge").textContent = `${number(state.overview.avg_surge)}×`;
  document.getElementById("kpi-highest-surge").textContent = `${number(state.overview.highest_surge)}×`;
  document.getElementById("kpi-model-r2").textContent = number(state.overview.model_r2, 4);
}

function buildComparisonTable() {
  const body = document.getElementById("comparison-table");
  body.innerHTML = state.modelMetrics.comparison.map((row) => {
    const same = state.modelMetrics.comparison.find((candidate) => candidate.model === row.model);
    return `
      <tr>
        <td>${row.model.replace(/_/g, " ")}</td>
        <td>${number(row.validation_mae)}</td>
        <td>${number(row.validation_rmse)}</td>
        <td>${number(row.validation_r2, 4)}</td>
        <td>${number(same.validation_mae)}</td>
        <td>${number(same.validation_rmse)}</td>
        <td>${number(same.validation_r2, 4)}</td>
      </tr>
    `;
  }).join("");
}

function renderPrediction(result) {
  document.getElementById("predicted-surge-value").textContent = `${number(result.predicted_surge)}×`;
  document.getElementById("predicted-surge-status").textContent = result.status_label;
  document.getElementById("predicted-surge-model").textContent = `Best model: ${result.model}`;

  const factors = document.getElementById("prediction-factors");
  factors.innerHTML = result.explanation.map((item) => `
    <div class="factor-item">
      <strong>${item.feature.replace(/_/g, " ")}</strong>
      <span>${item.comparison === "above" ? "↑" : item.comparison === "below" ? "↓" : "•"} ${formatReadableValue(item.value)} <small>vs ${formatReadableValue(item.reference)}</small></span>
    </div>
  `).join("");

  const warnings = document.getElementById("prediction-warnings");
  warnings.innerHTML = result.warnings.length ? result.warnings.map((item) => `<div class="factor-item"><strong>Warning</strong><span>${item}</span></div>`).join("") : "<div class='factor-item'><strong>OK</strong><span>No warnings.</span></div>";
}

function formatReadableValue(value) {
  const numeric = Number(value);
  if (Number.isFinite(numeric)) {
    return numeric.toFixed(2);
  }
  if (value === null || value === undefined || value === "") {
    return "n/a";
  }
  return String(value);
}

function buildPredictionPayload() {
  const festival = document.getElementById("is-festival").checked ? 1 : 0;
  return {
    trip_datetime: document.getElementById("trip-datetime").value,
    pickup_area: document.getElementById("pickup-area").value,
    dropoff_area: document.getElementById("dropoff-area").value,
    distance_km: Number(document.getElementById("distance-km").value),
    weather: document.getElementById("weather").value,
    traffic_level: Number(document.getElementById("traffic-level").value),
    estimated_demand: Number(document.getElementById("estimated-demand").value),
    estimated_supply: Number(document.getElementById("estimated-supply").value),
    is_festival: festival,
  };
}

async function predictSurge() {
  const errorBox = document.getElementById("predict-error");
  const payload = buildPredictionPayload();
  errorBox.hidden = true;

  try {
    const result = await api("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderPrediction(result);
  } catch (error) {
    errorBox.hidden = false;
    errorBox.textContent = error.message;
  }
}

function wirePredictionUI() {
  ["estimated-demand", "estimated-supply"].forEach((id) => {
    document.getElementById(id).addEventListener("input", calculateRatio);
  });
  document.getElementById("predict-btn").addEventListener("click", predictSurge);
}

function wireFilters() {
  ["demand-filter-area", "demand-filter-weather"].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => {
      const filtered = filteredRecords();
      renderDemandAnalytics(filtered);
      renderSurgeAnalytics(filtered);
      renderMapPage(filtered);
    });
  });
}

async function init() {
  bindNavigation();
  wirePredictionUI();

  const [status, overview, defaults, analyticsRecords, metrics, about] = await Promise.all([
    api("/api/status"),
    api("/api/overview"),
    api("/api/model/defaults"),
    api("/api/analytics/records"),
    api("/api/model/metrics"),
    api("/api/about"),
  ]);

  state.records = analyticsRecords.records;
  state.defaults = defaults;
  state.allowed = defaults.allowed_values;
  state.overview = overview;
  state.modelMetrics = metrics;
  state.about = about;

  populateSelect(document.getElementById("pickup-area"), state.allowed.pickup_area, "Choose pickup area");
  populateSelect(document.getElementById("dropoff-area"), state.allowed.dropoff_area, "Choose drop-off area");
  populateSelect(document.getElementById("weather"), state.allowed.weather, "Choose weather");
  populateSelect(document.getElementById("demand-filter-area"), state.allowed.pickup_area, "All areas");
  populateSelect(document.getElementById("demand-filter-weather"), state.allowed.weather, "All weather");

  populateFormDefaults();
  calculateRatio();
  updateHeaderMeta();
  updateKpis();
  buildComparisonTable();
  renderDashboard(state.records);
  renderDemandAnalytics(state.records);
  renderSurgeAnalytics(state.records);
  renderMapPage(state.records);
  renderPerformance();
  renderAbout();
  wireFilters();

  document.getElementById("sidebar-model-status").textContent = status.best_model;
}

document.addEventListener("DOMContentLoaded", init);