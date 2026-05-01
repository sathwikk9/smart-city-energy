const {
  Presentation,
  PresentationFile,
  FileBlob,
  row,
  column,
  grid,
  panel,
  text,
  image,
  shape,
  chart,
  rule,
  fill,
  hug,
  fixed,
  wrap,
  fr,
} = await import("@oai/artifact-tool");

const { paint, stroke } = await import("@oai/artifact-tool/presentation-jsx");
const fs = await import("node:fs/promises");
const path = await import("node:path");

const projectRoot = path.resolve("../..");
const outputRoot = path.join(projectRoot, "outputs");
const summary = JSON.parse(await fs.readFile(path.join(outputRoot, "analysis_summary.json"), "utf8"));
const metricsCsv = await fs.readFile(path.join(outputRoot, "tables/model_selection_metrics.csv"), "utf8");
const metrics = metricsCsv
  .trim()
  .split("\n")
  .slice(1)
  .map((line) => {
    const [model, cvRmse, cvStd, cvMae, cvR2] = line.split(",");
    return { model, cvRmse: Number(cvRmse), cvMae: Number(cvMae), cvR2: Number(cvR2) };
  });

async function fig(name) {
  return FileBlob.load(`scratch/assets/${name}`);
}

const figs = {
  target: await fig("02_target_distribution.png"),
  missing: await fig("01_missing_values.png"),
  area: await fig("04_area_energy_scatter.png"),
  corr: await fig("05_correlation_heatmap.png"),
  type: await fig("06_building_type_violin.png"),
  insulation: await fig("07_insulation_bar.png"),
  learning: await fig("learning_curve_gradient_boosting.png"),
  pred: await fig("11_predicted_vs_actual.png"),
  importance: await fig("13_feature_importance.png"),
};

const deck = Presentation.create({ slideSize: { width: 1920, height: 1080 } });

const C = {
  ink: "#102A43",
  muted: "#5C6B73",
  blue: "#164A60",
  sky: "#D8EDF3",
  gold: "#EDAE49",
  red: "#D1495B",
  green: "#6A994E",
  paper: "#F7FAFC",
  white: "#FFFFFF",
};

function metric(label, value, note, color = C.blue) {
  return panel(
    {
      width: fill,
      height: fixed(166),
      padding: { x: 26, y: 20 },
      fill: "#FFFFFF",
      stroke: "#D7E2E8",
      borderRadius: 8,
    },
    column({ gap: 8, width: fill, height: fill }, [
      text(label, { width: fill, height: hug, style: { fontSize: 20, color: C.muted, bold: true } }),
      text(value, { width: fill, height: hug, style: { fontSize: 48, color, bold: true } }),
      text(note, { width: fill, height: hug, style: { fontSize: 17, color: C.muted } }),
    ]),
  );
}

function titleSlide(title, kicker, subtitle) {
  const slide = deck.slides.add();
  slide.compose(
    grid(
      {
        width: fill,
        height: fill,
        columns: [fr(1.15), fr(0.85)],
        rows: [fr(1)],
        padding: 0,
      },
      [
        column(
          {
            width: fill,
            height: fill,
            padding: { x: 92, y: 92 },
            gap: 34,
            fill: C.blue,
          },
          [
            text(kicker, { width: fill, height: hug, style: { fontSize: 24, color: C.gold, bold: true } }),
            text(title, { width: wrap(980), height: hug, style: { fontSize: 86, color: C.white, bold: true } }),
            rule({ width: fixed(240), stroke: C.gold, weight: 6 }),
            text(subtitle, { width: wrap(900), height: hug, style: { fontSize: 31, color: "#D8EDF3" } }),
          ],
        ),
        column(
          {
            width: fill,
            height: fill,
            padding: { x: 60, y: 92 },
            gap: 24,
            fill: C.paper,
          },
          [
            metric("Buildings modeled", "5,200", "Smart city footprint records", C.blue),
            metric("Final test R²", summary.test_metrics.R2.toFixed(3), "Explained variance on holdout", C.green),
            metric("RMSE reduction", `${summary.test_metrics.Baseline_RMSE_Reduction_Pct.toFixed(1)}%`, "Vs. mean-only baseline", C.red),
          ],
        ),
      ],
    ),
    { frame: { left: 0, top: 0, width: 1920, height: 1080 }, baseUnit: 8 },
  );
}

function slideShell(title, subtitle, children) {
  const slide = deck.slides.add();
  slide.compose(
    column(
      { width: fill, height: fill, padding: { x: 82, y: 62 }, gap: 26, fill: C.paper },
      [
        column({ width: fill, height: hug, gap: 10 }, [
          text(title, { width: fill, height: hug, style: { fontSize: 52, color: C.ink, bold: true } }),
          text(subtitle, { width: wrap(1450), height: hug, style: { fontSize: 24, color: C.muted } }),
        ]),
        ...children,
      ],
    ),
    { frame: { left: 0, top: 0, width: 1920, height: 1080 }, baseUnit: 8 },
  );
}

function callout(textValue, color = C.blue) {
  return panel(
    { width: fill, height: hug, padding: { x: 24, y: 18 }, fill: C.white, stroke: "#D7E2E8", borderRadius: 8 },
    text(textValue, { width: fill, height: hug, style: { fontSize: 24, color, bold: true } }),
  );
}

titleSlide(
  "Predicting Building Energy Demand",
  "INT 6203 FINAL PROJECT",
  "An end-to-end machine learning solution for smart city grid planning and retrofit prioritization.",
);

slideShell("Problem Framing", "The project is a supervised regression task with planning and sustainability stakes.", [
  row({ width: fill, height: fill, gap: 26 }, [
    column({ width: fill, height: fill, gap: 20 }, [
      callout("Goal: estimate monthly kWh for unseen buildings with low error."),
      callout("Stakeholders: grid authority, sustainability office, district planners, building owners."),
      callout("Learning mode: batch training, refreshed as new city records arrive."),
      callout("Metrics: RMSE for peak-demand risk, MAE for typical miss, R² for explanatory power."),
    ]),
    image({
      blob: figs.target,
      width: fixed(840),
      height: fill,
      fit: "contain",
      alt: "Target distribution histogram",
    }),
  ]),
]);

slideShell("Data Reality", "The raw dataset is usable, but not clean enough to model without deliberate preparation.", [
  row({ width: fill, height: fill, gap: 30 }, [
    image({ blob: figs.missing, width: fixed(820), height: fill, fit: "contain", alt: "Missing values chart" }),
    column({ width: fill, height: fill, gap: 20 }, [
      metric("Rows", "5,200", "Complete building records", C.blue),
      metric("Columns", "18", "Structural, operating, district, and target fields", C.gold),
      metric("Missing fields", "5", "Humidity, HVAC, insulation, income, green space, appliance age", C.red),
    ]),
  ]),
]);

slideShell("Exploratory Findings", "EDA exposed nonlinear demand structure, high-end outliers, and policy-relevant category effects.", [
  grid({ width: fill, height: fill, columns: [fr(1), fr(1)], rows: [fr(1), fr(1)], columnGap: 28, rowGap: 22 }, [
    image({ blob: figs.area, width: fill, height: fill, fit: "contain", alt: "Area energy scatter" }),
    image({ blob: figs.corr, width: fill, height: fill, fit: "contain", alt: "Correlation heatmap" }),
    image({ blob: figs.type, width: fill, height: fill, fit: "contain", alt: "Building type violin" }),
    image({ blob: figs.insulation, width: fill, height: fill, fit: "contain", alt: "Insulation bar chart" }),
  ]),
]);

slideShell("Preparation Strategy", "Preprocessing is fit inside cross-validation to avoid leakage and keep the pipeline deployable.", [
  row({ width: fill, height: fill, gap: 24 }, [
    column({ width: fill, height: fill, gap: 18 }, [
      callout("Median imputation for skewed numeric fields."),
      callout("Mode imputation for categorical planning fields."),
      callout("1st/99th percentile feature caps to reduce leverage."),
      callout("One-hot encoding for nominal features; ordinal encoding for insulation A-E."),
      callout("RobustScaler for numeric columns with wide ranges."),
    ]),
    column({ width: fixed(650), height: fill, gap: 18 }, [
      metric("Engineered signals", "6", "Age, density, temperature stress, glass load, smart-device density", C.green),
      metric("Train/test split", "80/20", "Held-out test evaluated once", C.blue),
      metric("Leakage control", "Pipeline", "All fitting occurs inside folds", C.red),
    ]),
  ]),
]);

slideShell("Model Selection", "Gradient Boosting gave the best validation accuracy among three course-appropriate models.", [
  row({ width: fill, height: fill, gap: 28 }, [
    chart({
      chartType: "bar",
      width: fixed(900),
      height: fill,
      config: {
        title: { text: "5-fold CV RMSE by model" },
        categories: metrics.map((m) => m.model),
        series: [{ name: "CV RMSE", values: metrics.map((m) => Math.round(m.cvRmse)) }],
      },
    }),
    column({ width: fill, height: fill, gap: 18 }, [
      image({ blob: figs.learning, width: fill, height: fixed(470), fit: "contain", alt: "Gradient boosting learning curve" }),
      callout("Learning curves show Ridge underfits, Random Forest has more variance, and Gradient Boosting balances bias and variance best.", C.ink),
    ]),
  ]),
]);

slideShell("Fine-Tuned Result", "The final Gradient Boosting model is accurate enough for prioritization and transparent enough for planning.", [
  row({ width: fill, height: fill, gap: 26 }, [
    column({ width: fixed(520), height: fill, gap: 18 }, [
      metric("Test RMSE", `${Math.round(summary.test_metrics.RMSE).toLocaleString()} kWh`, "Peak-sensitive error", C.red),
      metric("Test MAE", `${Math.round(summary.test_metrics.MAE).toLocaleString()} kWh`, "Typical absolute miss", C.blue),
      metric("Test R²", summary.test_metrics.R2.toFixed(3), "Held-out explanatory power", C.green),
    ]),
    image({ blob: figs.pred, width: fill, height: fill, fit: "contain", alt: "Predicted vs actual plot" }),
  ]),
]);

slideShell("What Drives Energy Use", "Permutation importance translates the model into planning priorities.", [
  row({ width: fill, height: fill, gap: 30 }, [
    image({ blob: figs.importance, width: fixed(970), height: fill, fit: "contain", alt: "Feature importance chart" }),
    column({ width: fill, height: fill, gap: 20 }, [
      callout("Occupancy and building type explain much of the demand variation.", C.ink),
      callout("Older buildings remain a retrofit priority signal.", C.ink),
      callout("Solar panels and smart-device density point toward lower grid demand.", C.ink),
      callout("Interpretation is predictive, not causal: audits should validate interventions.", C.red),
    ]),
  ]),
]);

slideShell("Recommendations", "Use the model as a decision-support layer for capacity planning and retrofit targeting.", [
  grid({ width: fill, height: fill, columns: [fr(1), fr(1), fr(1)], rows: [fr(1)], columnGap: 26 }, [
    panel({ width: fill, height: fill, padding: { x: 30, y: 28 }, fill: C.white, stroke: "#D7E2E8", borderRadius: 8 }, column({ gap: 18, width: fill, height: fill }, [
      text("1", { width: fill, height: hug, style: { fontSize: 54, color: C.red, bold: true } }),
      text("Prioritize retrofits", { width: fill, height: hug, style: { fontSize: 34, color: C.ink, bold: true } }),
      text("Focus audits on older, high-occupancy buildings with weak envelope performance.", { width: fill, height: hug, style: { fontSize: 24, color: C.muted } }),
    ])),
    panel({ width: fill, height: fill, padding: { x: 30, y: 28 }, fill: C.white, stroke: "#D7E2E8", borderRadius: 8 }, column({ gap: 18, width: fill, height: fill }, [
      text("2", { width: fill, height: hug, style: { fontSize: 54, color: C.gold, bold: true } }),
      text("Forecast peak demand", { width: fill, height: hug, style: { fontSize: 34, color: C.ink, bold: true } }),
      text("Score buildings before seasonal peaks to inform grid resource allocation.", { width: fill, height: hug, style: { fontSize: 24, color: C.muted } }),
    ])),
    panel({ width: fill, height: fill, padding: { x: 30, y: 28 }, fill: C.white, stroke: "#D7E2E8", borderRadius: 8 }, column({ gap: 18, width: fill, height: fill }, [
      text("3", { width: fill, height: hug, style: { fontSize: 54, color: C.green, bold: true } }),
      text("Target incentives", { width: fill, height: hug, style: { fontSize: 34, color: C.ink, bold: true } }),
      text("Bundle solar, smart-device, and insulation incentives where predicted grid relief is largest.", { width: fill, height: hug, style: { fontSize: 24, color: C.muted } }),
    ])),
  ]),
]);

slideShell("Deliverables Map", "Everything is reproducible from the source script and packaged for Canvas submission.", [
  column({ width: fill, height: fill, gap: 18 }, [
    callout("Modified dataset: Smart_City_Energy_Preprocessed.csv and Advanced_Project_Workbook.xlsx", C.blue),
    callout("Source: smart_city_energy_ml.py plus a classroom-facing Jupyter notebook.", C.blue),
    callout("Report: seven-step DOCX with labeled figures, tables, code snippets, and decision rationale.", C.blue),
    callout("Deck: this editable PowerPoint presentation for a 10-15 minute walkthrough.", C.blue),
  ]),
]);

const pptxBlob = await PresentationFile.exportPptx(deck);
await pptxBlob.save("output/Smart_City_Energy_Final_Presentation.pptx");
console.log("saved output/Smart_City_Energy_Final_Presentation.pptx");
