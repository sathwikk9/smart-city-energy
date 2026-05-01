import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TABLES = OUT / "tables"
REPORTS = OUT / "reports"
DATA = ROOT / "data"
REPORTS.mkdir(parents=True, exist_ok=True)


ACCENT = RGBColor(22, 74, 96)
GOLD = "EDAE49"
BLUE = "164A60"
LIGHT = "EAF3F6"


def read_csv(name):
    return pd.read_csv(TABLES / name)


def add_title(doc, title, subtitle):
    section = doc.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.72)
    section.right_margin = Inches(0.72)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run("SMART CITY ENERGY FOOTPRINT")
    run.font.size = Pt(11)
    run.font.bold = True
    run.font.color.rgb = RGBColor(91, 91, 91)
    p = doc.add_paragraph()
    run = p.add_run(title)
    run.font.size = Pt(28)
    run.font.bold = True
    run.font.color.rgb = ACCENT
    p.paragraph_format.space_after = Pt(6)
    p = doc.add_paragraph()
    run = p.add_run(subtitle)
    run.font.size = Pt(13)
    run.font.color.rgb = RGBColor(65, 65, 65)
    doc.add_paragraph()


def style_doc(doc):
    styles = doc.styles
    styles["Normal"].font.name = "Aptos"
    styles["Normal"].font.size = Pt(10)
    for style_name, size in [("Heading 1", 17), ("Heading 2", 13), ("Heading 3", 11)]:
        style = styles[style_name]
        style.font.name = "Aptos Display"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = ACCENT
    styles["Caption"].font.size = Pt(8.5)
    styles["Caption"].font.italic = True
    styles["Caption"].font.color.rgb = RGBColor(89, 89, 89)


def paragraph(doc, text, bold_prefix=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.08
    if bold_prefix and text.startswith(bold_prefix):
        run = p.add_run(bold_prefix)
        run.bold = True
        p.add_run(text[len(bold_prefix) :])
    else:
        p.add_run(text)
    return p


def bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(2)
        p.add_run(item)


def add_table(doc, df, title=None, max_rows=12):
    if title:
        p = doc.add_paragraph()
        run = p.add_run(title)
        run.bold = True
        run.font.color.rgb = ACCENT
    df = df.head(max_rows).copy()
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Light Shading Accent 1"
    hdr = table.rows[0].cells
    for i, col in enumerate(df.columns):
        hdr[i].text = str(col)
        hdr[i].paragraphs[0].runs[0].bold = True
    for _, row in df.iterrows():
        cells = table.add_row().cells
        for i, val in enumerate(row):
            if isinstance(val, float):
                text = f"{val:,.3f}" if abs(val) < 100 else f"{val:,.1f}"
            else:
                text = str(val)
            cells[i].text = text
    doc.add_paragraph()
    return table


def add_figure(doc, filename, caption, width=6.6):
    path = FIG / filename
    if path.exists():
        doc.add_picture(str(path), width=Inches(width))
        cap = doc.add_paragraph(caption, style="Caption")
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_code_block(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.18)
    p.paragraph_format.right_indent = Inches(0.18)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    run.font.name = "Menlo"
    run.font.size = Pt(8.2)
    run.font.color.rgb = RGBColor(39, 39, 39)


def build_workbook(summary):
    clean = pd.read_csv(DATA / "Smart_City_Energy_Preprocessed.csv")
    metrics = read_csv("model_selection_metrics.csv")
    final = read_csv("final_test_metrics.csv")
    importance = read_csv("feature_importance.csv").head(20)
    tune = read_csv("tuning_results.csv").head(20)
    outliers = read_csv("outlier_summary.csv")
    preds = read_csv("test_predictions.csv").head(200)
    cat = read_csv("categorical_energy_summary.csv")

    wb = Workbook()
    ws = wb.active
    ws.title = "Executive Summary"
    ws["A1"] = "Smart City Energy ML Project"
    ws["A1"].font = Font(size=18, bold=True, color=BLUE)
    summary_rows = [
        ("Dataset rows", summary["rows"]),
        ("Dataset variables", summary["columns"]),
        ("Target", summary["target"]),
        ("Final model", summary["best_model"]),
        ("Best CV RMSE", summary["best_cv_rmse"]),
        ("Test RMSE", summary["test_metrics"]["RMSE"]),
        ("Test MAE", summary["test_metrics"]["MAE"]),
        ("Test R²", summary["test_metrics"]["R2"]),
        ("RMSE reduction vs baseline", summary["test_metrics"]["Baseline_RMSE_Reduction_Pct"] / 100),
    ]
    for r, (label, value) in enumerate(summary_rows, start=3):
        ws.cell(r, 1, label)
        ws.cell(r, 2, value)
    ws["B11"].number_format = "0.0%"
    ws["A14"] = "Planning Recommendations"
    ws["A14"].font = Font(bold=True, color=BLUE)
    recs = [
        "Prioritize audits for older, high-occupancy buildings with weak insulation.",
        "Use the model to flag peak-demand buildings before seasonal grid planning.",
        "Target solar and smart-device incentives where expected grid-demand reduction is largest.",
    ]
    for i, rec in enumerate(recs, start=15):
        ws.cell(i, 1, rec)

    def sheet_from_df(name, df):
        sheet = wb.create_sheet(name[:31])
        for c_idx, col in enumerate(df.columns, start=1):
            cell = sheet.cell(1, c_idx, col)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor=BLUE)
            cell.alignment = Alignment(wrap_text=True)
        for r_idx, row in enumerate(df.itertuples(index=False), start=2):
            for c_idx, value in enumerate(row, start=1):
                sheet.cell(r_idx, c_idx, value)
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for col_idx, col in enumerate(df.columns, start=1):
            values = [str(col)] + [str(v) for v in df[col].head(100)]
            width = min(max(len(max(values, key=len)) + 2, 10), 34)
            sheet.column_dimensions[get_column_letter(col_idx)].width = width
        return sheet

    sheet_from_df("Cleaned Dataset", clean)
    metric_sheet = sheet_from_df("Model Metrics", metrics)
    sheet_from_df("Final Metrics", final)
    sheet_from_df("Feature Importance", importance)
    sheet_from_df("Tuning Top Runs", tune)
    sheet_from_df("Outliers", outliers)
    sheet_from_df("Prediction Audit", preds)
    sheet_from_df("Category Summary", cat)

    chart = BarChart()
    chart.title = "Model CV RMSE"
    chart.y_axis.title = "RMSE (kWh)"
    chart.x_axis.title = "Model"
    values = Reference(metric_sheet, min_col=2, min_row=1, max_row=metrics.shape[0] + 1)
    cats = Reference(metric_sheet, min_col=1, min_row=2, max_row=metrics.shape[0] + 1)
    chart.add_data(values, titles_from_data=True)
    chart.set_categories(cats)
    chart.height = 7
    chart.width = 13
    ws.add_chart(chart, "D3")

    output = DATA / "Smart_City_Energy_Advanced_Project_Workbook.xlsx"
    wb.save(output)
    return output


def build_report(summary):
    model_metrics = read_csv("model_selection_metrics.csv")
    final_metrics = read_csv("final_test_metrics.csv")
    outliers = read_csv("outlier_summary.csv")
    correlations = pd.read_csv(TABLES / "target_correlations.csv")
    cat = read_csv("categorical_energy_summary.csv")
    importance = read_csv("feature_importance.csv")
    learning = read_csv("learning_curve_summary.csv")
    missing = pd.read_csv(TABLES / "missing_counts.csv")
    clean_desc = pd.read_csv(TABLES / "preprocessed_describe.csv")

    doc = Document()
    style_doc(doc)
    add_title(
        doc,
        "Advanced Predictive Modeling Report",
        "Estimating monthly building energy consumption for a metropolitan smart city sustainability office",
    )

    paragraph(
        doc,
        f"This report follows the seven-step machine learning workflow specified in the project brief. The final model is a tuned Gradient Boosting regressor with test RMSE {summary['test_metrics']['RMSE']:,.0f} kWh, MAE {summary['test_metrics']['MAE']:,.0f} kWh, and R² {summary['test_metrics']['R2']:.3f}. Compared with a mean-only baseline, it reduces RMSE by {summary['test_metrics']['Baseline_RMSE_Reduction_Pct']:.1f}%.",
    )
    add_table(doc, final_metrics, "Final Model Performance", max_rows=5)

    doc.add_heading("Step 1: Look at the Big Picture", level=1)
    paragraph(doc, "The dataset represents 5,200 buildings across city districts, combining structural variables, operational characteristics, environmental conditions, and sustainability indicators. The practical decision problem is monthly grid-demand anticipation: planners need accurate estimates of building-level energy consumption so they can schedule capacity, prioritize retrofits, and design incentives.")
    bullets(
        doc,
        [
            "Stakeholders: grid management authority, sustainability office, building owners, district planners, and residents affected by reliability and energy costs.",
            "Objective: minimize prediction error on unseen buildings while preserving interpretable drivers for planning decisions.",
            "Learning type: supervised learning because each record includes a labeled target, Monthly_Energy_kWh.",
            "Task type: regression because the target is continuous kWh consumption, not a class label.",
            "Learning mode: batch learning, appropriate because the project uses a fixed historical dataset and periodic model refreshes are realistic for city planning.",
            "Primary metrics: RMSE for peak-demand penalty, MAE for typical absolute error, and R² for explanatory power.",
        ],
    )

    doc.add_heading("Step 2: Get the Data", level=1)
    paragraph(doc, f"The source workbook contains a Dataset sheet and a Data Dictionary sheet. The model-ready source table has {summary['rows']:,} rows and {summary['columns']} variables including the target. Building_ID is retained for auditability but excluded from prediction.")
    add_code_block(
        doc,
        "df = pd.read_excel('Smart_City_Energy_Dataset.xlsx', sheet_name='Dataset')\n"
        "dictionary = pd.read_excel('Smart_City_Energy_Dataset.xlsx', sheet_name='Data Dictionary')\n"
        "df.info(); df.describe(include='all').T",
    )
    add_table(doc, missing.rename(columns={"Unnamed: 0": "feature"}).query("missing_count > 0"), "Columns Requiring Missing-Value Treatment", max_rows=8)
    paragraph(doc, "Key data-quality flags include right-skewed floor area, high occupant counts, very old appliance records, and a long-tailed target distribution. These are plausible urban edge cases rather than obvious data-entry failures, so the target was retained while feature outliers were capped inside the training pipeline.")
    add_figure(doc, "01_missing_values.png", "Figure 1. Missingness is concentrated in five planning and operational fields; this motivates median or mode imputation inside the preprocessing pipeline.")

    doc.add_heading("Step 3: Explore and Visualize the Data", level=1)
    paragraph(doc, "EDA used histograms, box plots, scatter plots, heatmaps, violin plots, and grouped bar charts. Energy consumption is strongly right-skewed, and the strongest numerical positive relationship with the target is Num_Occupants.")
    add_figure(doc, "02_target_distribution.png", "Figure 2. Monthly energy use is right-skewed, confirming that RMSE should be paired with MAE.")
    add_figure(doc, "03_outlier_boxplots.png", "Figure 3. Floor area, occupant count, appliance age, and target energy contain high-end outliers.")
    add_table(doc, outliers, "IQR-Based Outlier Screen", max_rows=8)
    add_figure(doc, "04_area_energy_scatter.png", "Figure 4. Larger buildings generally consume more energy, but building type moderates the relationship.")
    add_figure(doc, "05_correlation_heatmap.png", "Figure 5. Correlations reveal occupancy and building age as important linear signals, while solar and smart-device density show negative associations.")
    add_table(doc, correlations.sort_values("correlation_with_target", ascending=False).head(6), "Strongest Positive Correlations with Target", max_rows=6)
    add_table(doc, correlations.sort_values("correlation_with_target").head(6), "Strongest Negative Correlations with Target", max_rows=6)
    add_figure(doc, "06_building_type_violin.png", "Figure 6. Building type produces clear shifts in the energy distribution.")
    add_figure(doc, "07_insulation_bar.png", "Figure 7. Weaker insulation ratings are associated with higher average monthly consumption.")
    add_figure(doc, "08_solar_bar.png", "Figure 8. Buildings with solar panels show lower average grid energy demand.")
    paragraph(doc, "Four data-supported findings: high occupancy is the strongest positive numerical signal; older buildings consume more energy; smart-device density and solar panels are associated with lower grid demand; and building type materially changes both median energy use and spread.")

    doc.add_heading("Step 4: Prepare the Data", level=1)
    paragraph(doc, "Preprocessing was implemented as a leakage-safe sklearn pipeline. Numeric imputers, quantile caps, scalers, ordinal encoders, and one-hot encoders are fit only on training folds during cross-validation.")
    bullets(
        doc,
        [
            "Missing numeric fields: median imputation because several variables are skewed.",
            "Missing categorical fields: mode imputation to preserve existing category definitions.",
            "Outliers: 1st/99th percentile feature capping within the training pipeline; the target remains uncapped to preserve true peak-demand cases.",
            "Encoding: one-hot for nominal categories and ordered ordinal encoding for insulation rating A-E.",
            "Scaling: RobustScaler for numeric features because the dataset contains long-tailed building sizes and occupant counts.",
            "Split: 80% training and 20% held-out test, with all preprocessing fit after the split.",
        ],
    )
    paragraph(doc, "Feature engineering added Building_Age_Yrs, Area_per_Floor_sqm, Occupants_per_100sqm, Temp_Deviation_C, Glass_Load_Index, and Smart_Device_Density. These features convert raw fields into planning signals tied to building age, density, temperature stress, envelope exposure, and technology adoption.")
    add_code_block(
        doc,
        "preprocessor = ColumnTransformer([\n"
        "    ('num', numeric_pipeline, numeric_cols),\n"
        "    ('insulation', ordinal_pipeline, ['Insulation_Rating']),\n"
        "    ('cat', categorical_pipeline, categorical_cols)\n"
        "])\n"
        "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)",
    )

    doc.add_heading("Step 5: Select and Train Models", level=1)
    paragraph(doc, "Three model families were compared: Ridge Regression as an interpretable linear baseline, Random Forest as a bagged nonlinear ensemble, and Gradient Boosting as a sequential error-correcting ensemble. All models used the same preprocessing contract and 5-fold cross-validation.")
    add_table(doc, model_metrics, "Cross-Validated Model Comparison", max_rows=5)
    add_figure(doc, "09_model_comparison.png", "Figure 9. Gradient Boosting achieved the lowest cross-validated RMSE and was selected for fine-tuning.")
    add_table(doc, learning, "Learning-Curve Summary", max_rows=5)
    add_figure(doc, "learning_curve_ridge_regression.png", "Figure 10. Ridge learning curve: the linear baseline has high bias on this nonlinear problem.")
    add_figure(doc, "learning_curve_random_forest.png", "Figure 11. Random Forest learning curve: a larger training gap indicates variance but solid nonlinear fit.")
    add_figure(doc, "learning_curve_gradient_boosting.png", "Figure 12. Gradient Boosting balances fit and validation error more effectively than the alternatives.")

    doc.add_heading("Step 6: Fine-Tune the Best Model", level=1)
    paragraph(doc, f"Gradient Boosting was tuned with 5-fold cross-validation over n_estimators, learning_rate, max_depth, min_samples_leaf, and subsample. The best setting was {summary['best_params']}. Mean CV RMSE was {summary['best_cv_rmse']:,.0f} kWh.")
    add_figure(doc, "10_tuning_heatmap.png", "Figure 13. The tuning surface shows that lower learning rates paired with more estimators produced the strongest validation performance.")
    paragraph(doc, f"The held-out test result was RMSE {summary['test_metrics']['RMSE']:,.0f} kWh, MAE {summary['test_metrics']['MAE']:,.0f} kWh, and R² {summary['test_metrics']['R2']:.3f}. This is close to the cross-validated score, so there is no major evidence that the final tuning pass overfit the validation folds.")

    doc.add_heading("Step 7: Present the Solution", level=1)
    paragraph(doc, "The final model gives the city a building-level energy estimator that is accurate enough for prioritization and interpretable enough to guide policy. The most important signals should be treated as planning indicators, not causal proof.")
    add_figure(doc, "11_predicted_vs_actual.png", "Figure 14. Predicted vs. actual values cluster around the ideal line, with larger residuals among extreme high-consumption buildings.")
    add_figure(doc, "12_residuals.png", "Figure 15. Residuals are mostly centered near zero but widen for high predicted consumption.")
    add_figure(doc, "13_feature_importance.png", "Figure 16. Permutation importance ranks building type, occupancy, size, age, and envelope/technology signals as the strongest predictive drivers.")
    add_table(doc, importance.head(10), "Top Feature Importance Signals", max_rows=10)
    bullets(
        doc,
        [
            "Recommendation 1: prioritize audits and retrofit funding for older, high-occupancy buildings with weak envelope performance.",
            "Recommendation 2: combine solar-panel incentives with smart-device programs in districts where model predictions indicate high avoidable grid demand.",
            "Recommendation 3: use monthly model scoring as an early-warning list for grid-capacity planning before seasonal demand spikes.",
            "Limitation: the dataset is cross-sectional, so the model cannot fully learn time-series seasonality or policy changes.",
            "Limitation: feature importance is predictive rather than causal; intervention decisions should be validated with audits or experiments.",
        ],
    )

    doc.add_section(WD_SECTION.NEW_PAGE)
    doc.add_heading("Appendix: Reproducibility Map", level=1)
    paragraph(doc, "All source code, figures, tables, model artifacts, the cleaned dataset, and the project workbook are generated from the scripts in the src folder. The notebook is included as a classroom-facing companion, while the Python script is the authoritative reproducible pipeline.")
    add_table(doc, clean_desc.reset_index().head(12), "Cleaned Dataset Descriptive Statistics Preview", max_rows=12)

    output = REPORTS / "Smart_City_Energy_Final_Report.docx"
    doc.save(output)
    return output


def main():
    summary = json.loads((OUT / "analysis_summary.json").read_text(encoding="utf-8"))
    workbook = build_workbook(summary)
    report = build_report(summary)
    print(json.dumps({"workbook": str(workbook), "report": str(report)}, indent=2))


if __name__ == "__main__":
    main()
