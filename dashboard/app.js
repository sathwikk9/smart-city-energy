const fmt = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const pct = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1 });

async function loadJson(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`Could not load ${path}`);
  return res.json();
}

async function loadCsv(path) {
  const text = await fetch(path).then((r) => r.text());
  const [headerLine, ...lines] = text.trim().split(/\r?\n/);
  const headers = headerLine.split(",");
  return lines.map((line) => {
    const values = line.split(",");
    return Object.fromEntries(headers.map((h, i) => [h, values[i]]));
  });
}

function metricCard(label, value, note) {
  return `
    <article class="metric-card">
      <span>${label}</span>
      <strong>${value}</strong>
      <em>${note}</em>
    </article>
  `;
}

function renderMetrics(summary) {
  document.querySelector("#metricGrid").innerHTML = [
    metricCard("Buildings", fmt.format(summary.rows), "city records modeled"),
    metricCard("Variables", summary.columns, "raw dataset fields"),
    metricCard("Best Model", summary.best_model, "selected after CV"),
    metricCard("Test RMSE", `${fmt.format(summary.test_metrics.RMSE)} kWh`, "held-out error"),
    metricCard("Test MAE", `${fmt.format(summary.test_metrics.MAE)} kWh`, "typical miss"),
    metricCard("Test R²", summary.test_metrics.R2.toFixed(3), "variance explained"),
    metricCard("Baseline Reduction", `${pct.format(summary.test_metrics.Baseline_RMSE_Reduction_Pct)}%`, "RMSE improvement"),
  ].join("");
}

function renderModelComparison(rows) {
  const sorted = [...rows].sort((a, b) => Number(a.cv_rmse_mean) - Number(b.cv_rmse_mean));
  const maxRmse = Math.max(...sorted.map((r) => Number(r.cv_rmse_mean)));

  document.querySelector("#modelBars").innerHTML = sorted
    .map((r) => {
      const rmse = Number(r.cv_rmse_mean);
      const width = Math.max(8, 100 - (rmse / maxRmse) * 38);
      return `
        <div class="bar-row">
          <div class="bar-label">${r.model}</div>
          <div class="bar-track" aria-label="${r.model} CV RMSE ${Math.round(rmse)}">
            <div class="bar-fill" style="width:${width}%"></div>
          </div>
          <div class="bar-value">${fmt.format(rmse)} kWh</div>
        </div>
      `;
    })
    .join("");

  document.querySelector("#modelTable tbody").innerHTML = sorted
    .map(
      (r) => `
        <tr>
          <td>${r.model}</td>
          <td>${fmt.format(Number(r.cv_rmse_mean))}</td>
          <td>${fmt.format(Number(r.cv_mae_mean))}</td>
          <td>${Number(r.cv_r2_mean).toFixed(3)}</td>
          <td>${Number(r.train_r2).toFixed(3)}</td>
        </tr>
      `,
    )
    .join("");
}

async function init() {
  try {
    const [summary, models] = await Promise.all([
      loadJson("../outputs/analysis_summary.json"),
      loadCsv("../outputs/tables/model_selection_metrics.csv"),
    ]);
    renderMetrics(summary);
    renderModelComparison(models);
  } catch (error) {
    document.querySelector("#metricGrid").innerHTML = metricCard(
      "Dashboard Data",
      "Load Error",
      "Start the server from the mlproject folder.",
    );
    console.error(error);
  }
}

init();
