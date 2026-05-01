# Smart City Building Energy Footprint ML Project

This workspace contains a complete final-project package for predicting monthly building energy consumption (`Monthly_Energy_kWh`) from the Smart City Building Energy Footprint dataset.

## Main Deliverables

- `dashboard/index.html` - local web dashboard for presenting results in a browser.
- `data/Smart_City_Energy_Preprocessed.csv` - cleaned and feature-engineered dataset.
- `data/Smart_City_Energy_Advanced_Project_Workbook.xlsx` - Excel workbook with cleaned data, model metrics, tuning runs, feature importance, outliers, and prediction audit.
- `SmartCity_Energy_Final_Project.ipynb` - classroom-facing notebook companion.
- `src/smart_city_energy_ml.py` - authoritative reproducible ML pipeline.
- `outputs/reports/Smart_City_Energy_Final_Report.docx` - seven-step project report.
- `outputs/reports/Smart_City_Energy_Final_Presentation.pptx` - editable PowerPoint slide deck.
- `outputs/models/final_gradient_boosting_model.joblib` - final trained model pipeline.

## Reproduce the Analysis

The Excel source was converted once into `data/raw_dataset.csv` and `data/raw_data_dictionary.csv` so the local scikit-learn Python environment can run without Excel-reader issues.

```bash
MPLCONFIGDIR=outputs/.matplotlib python3 src/smart_city_energy_ml.py
/Users/sathwik/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 src/build_report_and_workbook.py
```

## Present in the Browser

Start the local project dashboard:

```bash
python3 src/serve_dashboard.py
```

Then open:

```text
http://127.0.0.1:8765/dashboard/
```

After GitHub Pages is enabled, the public dashboard URL will be:

```text
https://sathwikk9.github.io/smart-city-energy/
```

## Deploy on GitHub Pages

This project is ready for GitHub Pages. The root `index.html` automatically opens the dashboard in `dashboard/`.

Beginner flow:

1. Create a new empty repository on GitHub.
2. In Terminal, from this folder, initialize Git and commit the project.
3. Connect the folder to your GitHub repository.
4. Push to GitHub.
5. In GitHub, go to `Settings` -> `Pages`.
6. Set source to `Deploy from a branch`, branch `main`, folder `/root`.
7. Open the Pages URL GitHub gives you.

## Final Model Snapshot

- Final model: tuned Gradient Boosting Regressor
- Test RMSE: 5,361.98 kWh
- Test MAE: 2,066.94 kWh
- Test R²: 0.819
- RMSE reduction versus mean baseline: 57.46%

## Notes

The DOCX report render check could not be completed because LibreOffice/`soffice` is not installed in this environment. The DOCX was generated structurally with `python-docx`; the PowerPoint package quality check passed with 10 slides, 9 embedded PNGs, 1 chart, and no placeholder or zero-byte media.
