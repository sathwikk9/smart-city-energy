import argparse
import json
import math
import os
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    cross_validate,
    learning_curve,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler


RANDOM_STATE = 42
TARGET = "Monthly_Energy_kWh"
ID_COL = "Building_ID"
INSULATION_ORDER = ["A", "B", "C", "D", "E"]


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip numeric columns using training-set quantiles to reduce leverage."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.lower_bounds_ = frame.quantile(self.lower)
        self.upper_bounds_ = frame.quantile(self.upper)
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        return frame.clip(self.lower_bounds_, self.upper_bounds_, axis=1).to_numpy()


def rmse(y_true, y_pred):
    return math.sqrt(mean_squared_error(y_true, y_pred))


def metrics_dict(y_true, y_pred):
    baseline = np.repeat(np.mean(y_true), len(y_true))
    model_rmse = rmse(y_true, y_pred)
    baseline_rmse = rmse(y_true, baseline)
    return {
        "RMSE": model_rmse,
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
        "Baseline_RMSE_Reduction_Pct": 100 * (1 - model_rmse / baseline_rmse),
    }


def ensure_dirs(root):
    for child in ["figures", "tables", "models", "reports"]:
        (root / child).mkdir(parents=True, exist_ok=True)


def load_data(input_path):
    input_path = Path(input_path)
    if input_path.suffix.lower() == ".csv":
        dataset = pd.read_csv(input_path)
        dictionary_path = input_path.with_name("raw_data_dictionary.csv")
        dictionary = pd.read_csv(dictionary_path) if dictionary_path.exists() else pd.DataFrame()
        return dataset, dictionary
    dataset = pd.read_excel(input_path, sheet_name="Dataset")
    dictionary = pd.read_excel(input_path, sheet_name="Data Dictionary")
    return dataset, dictionary


def add_features(df):
    out = df.copy()
    out["Building_Age_Yrs"] = 2026 - out["Year_Built"]
    out["Area_per_Floor_sqm"] = out["Floor_Area_sqm"] / out["Num_Floors"].replace(0, np.nan)
    out["Occupants_per_100sqm"] = out["Num_Occupants"] / (out["Floor_Area_sqm"] / 100).replace(0, np.nan)
    out["Temp_Deviation_C"] = (out["Avg_Monthly_Temp_C"] - 18).abs()
    out["Glass_Load_Index"] = out["Windows_to_Wall_Pct"] * out["Avg_Monthly_Temp_C"].clip(lower=0)
    out["Smart_Device_Density"] = out["Num_Smart_Devices"] / (out["Floor_Area_sqm"] / 100).replace(0, np.nan)
    return out


def get_columns(df):
    feature_cols = [c for c in df.columns if c not in [TARGET, ID_COL]]
    ordinal_cols = ["Insulation_Rating"]
    categorical_cols = [
        "Building_Type",
        "HVAC_Type",
        "District",
        "Neighborhood_Income_Level",
    ]
    numeric_cols = [
        c
        for c in feature_cols
        if c not in ordinal_cols + categorical_cols and pd.api.types.is_numeric_dtype(df[c])
    ]
    return numeric_cols, ordinal_cols, categorical_cols


def build_preprocessor(numeric_cols, ordinal_cols, categorical_cols):
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("clipper", QuantileClipper(lower=0.01, upper=0.99)),
            ("scaler", RobustScaler()),
        ]
    )
    ordinal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ordinal",
                OrdinalEncoder(
                    categories=[INSULATION_ORDER],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("insulation", ordinal_pipeline, ordinal_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_models(preprocessor):
    return {
        "Ridge Regression": Pipeline(
            [("preprocess", preprocessor), ("model", Ridge(alpha=10.0))]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocess", preprocessor),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=180,
                        max_depth=None,
                        min_samples_leaf=2,
                        n_jobs=1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("preprocess", preprocessor),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=240,
                        learning_rate=0.06,
                        max_depth=3,
                        min_samples_leaf=4,
                        subsample=0.9,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def save_plot(path):
    plt.tight_layout()
    plt.savefig(path, dpi=190, bbox_inches="tight")
    plt.close()


def plot_eda(df, out_dir):
    sns.set_theme(style="whitegrid", context="notebook")

    missing_pct = df.isna().mean().mul(100).sort_values(ascending=False)
    missing_pct = missing_pct[missing_pct > 0]
    plt.figure(figsize=(9, 4.8))
    sns.barplot(x=missing_pct.values, y=missing_pct.index, color="#40798C")
    plt.title("Missing Values by Feature")
    plt.xlabel("Missing values (%)")
    plt.ylabel("Feature")
    save_plot(out_dir / "01_missing_values.png")

    plt.figure(figsize=(9, 5.2))
    sns.histplot(df[TARGET], bins=45, kde=True, color="#D1495B")
    plt.title("Distribution of Monthly Building Energy Consumption")
    plt.xlabel("Monthly energy consumption (kWh)")
    plt.ylabel("Number of buildings")
    save_plot(out_dir / "02_target_distribution.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    variables = ["Floor_Area_sqm", "Num_Occupants", "Avg_Appliance_Age_Yrs", TARGET]
    for ax, col in zip(axes.ravel(), variables):
        sns.boxplot(x=df[col], ax=ax, color="#EDAE49")
        ax.set_title(f"Outlier screen: {col}")
        ax.set_xlabel(col)
    save_plot(out_dir / "03_outlier_boxplots.png")

    plt.figure(figsize=(8.8, 5.5))
    sns.scatterplot(
        data=df,
        x="Floor_Area_sqm",
        y=TARGET,
        hue="Building_Type",
        alpha=0.68,
        s=34,
        edgecolor=None,
    )
    plt.title("Energy Consumption Rises with Floor Area, Especially for Non-Residential Uses")
    plt.xlabel("Floor area (sqm)")
    plt.ylabel("Monthly energy consumption (kWh)")
    plt.legend(title="Building type", fontsize=8, title_fontsize=9)
    save_plot(out_dir / "04_area_energy_scatter.png")

    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr(numeric_only=True)
    plt.figure(figsize=(12, 9))
    sns.heatmap(corr, cmap="vlag", center=0, linewidths=0.35, cbar_kws={"shrink": 0.75})
    plt.title("Correlation Matrix for Numerical Features")
    save_plot(out_dir / "05_correlation_heatmap.png")

    plt.figure(figsize=(10, 5.5))
    order = df.groupby("Building_Type")[TARGET].median().sort_values(ascending=False).index
    sns.violinplot(
        data=df,
        x="Building_Type",
        y=TARGET,
        order=order,
        inner="quartile",
        palette="Set2",
        hue="Building_Type",
        legend=False,
    )
    plt.title("Energy Consumption by Building Type")
    plt.xlabel("Building type")
    plt.ylabel("Monthly energy consumption (kWh)")
    save_plot(out_dir / "06_building_type_violin.png")

    plt.figure(figsize=(9, 5.2))
    insulation_order = [x for x in INSULATION_ORDER if x in df["Insulation_Rating"].dropna().unique()]
    sns.barplot(
        data=df,
        x="Insulation_Rating",
        y=TARGET,
        order=insulation_order,
        errorbar=("ci", 95),
        color="#6A994E",
    )
    plt.title("Average Energy Use by Insulation Rating")
    plt.xlabel("Insulation rating (A = best, E = weakest)")
    plt.ylabel("Mean monthly energy consumption (kWh)")
    save_plot(out_dir / "07_insulation_bar.png")

    plt.figure(figsize=(9.5, 5.2))
    solar_summary = df.groupby("Solar_Panels")[TARGET].mean().rename({0: "No solar", 1: "Solar"}).reset_index()
    solar_summary["Solar_Panels"] = solar_summary["Solar_Panels"].map({0: "No solar panels", 1: "Solar panels"})
    sns.barplot(data=solar_summary, x="Solar_Panels", y=TARGET, color="#277DA1")
    plt.title("Solar Panel Buildings Show Lower Average Grid Energy Demand")
    plt.xlabel("Solar panel status")
    plt.ylabel("Mean monthly energy consumption (kWh)")
    save_plot(out_dir / "08_solar_bar.png")

    return corr


def iqr_outliers(df, cols):
    rows = []
    for col in cols:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        mask = (df[col] < low) | (df[col] > high)
        rows.append(
            {
                "feature": col,
                "lower_bound": low,
                "upper_bound": high,
                "outlier_count": int(mask.sum()),
                "example_buildings": ", ".join(df.loc[mask, ID_COL].head(8).astype(str)),
            }
        )
    return pd.DataFrame(rows)


def plot_learning_curves(models, X, y, out_dir):
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    summaries = []
    for name, pipe in models.items():
        train_sizes, train_scores, val_scores = learning_curve(
            pipe,
            X,
            y,
            train_sizes=np.linspace(0.2, 1.0, 5),
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=1,
        )
        train_rmse = -train_scores
        val_rmse = -val_scores
        plt.figure(figsize=(8.8, 5.2))
        plt.plot(train_sizes, train_rmse.mean(axis=1), marker="o", label="Training RMSE")
        plt.fill_between(
            train_sizes,
            train_rmse.mean(axis=1) - train_rmse.std(axis=1),
            train_rmse.mean(axis=1) + train_rmse.std(axis=1),
            alpha=0.18,
        )
        plt.plot(train_sizes, val_rmse.mean(axis=1), marker="o", label="Validation RMSE")
        plt.fill_between(
            train_sizes,
            val_rmse.mean(axis=1) - val_rmse.std(axis=1),
            val_rmse.mean(axis=1) + val_rmse.std(axis=1),
            alpha=0.18,
        )
        plt.title(f"Learning Curve: {name}")
        plt.xlabel("Training samples")
        plt.ylabel("RMSE (kWh, lower is better)")
        plt.legend()
        save_plot(out_dir / f"learning_curve_{name.lower().replace(' ', '_')}.png")
        summaries.append(
            {
                "model": name,
                "final_train_rmse": float(train_rmse.mean(axis=1)[-1]),
                "final_validation_rmse": float(val_rmse.mean(axis=1)[-1]),
                "generalization_gap_rmse": float(val_rmse.mean(axis=1)[-1] - train_rmse.mean(axis=1)[-1]),
            }
        )
    return pd.DataFrame(summaries)


def model_selection(models, X_train, y_train):
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    fitted = {}
    for name, pipe in models.items():
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "rmse": "neg_root_mean_squared_error",
                "mae": "neg_mean_absolute_error",
                "r2": "r2",
            },
            n_jobs=1,
            return_train_score=True,
        )
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        train_pred = pipe.predict(X_train)
        rows.append(
            {
                "model": name,
                "cv_rmse_mean": -scores["test_rmse"].mean(),
                "cv_rmse_std": scores["test_rmse"].std(),
                "cv_mae_mean": -scores["test_mae"].mean(),
                "cv_r2_mean": scores["test_r2"].mean(),
                "train_rmse": rmse(y_train, train_pred),
                "train_mae": mean_absolute_error(y_train, train_pred),
                "train_r2": r2_score(y_train, train_pred),
            }
        )
    return pd.DataFrame(rows).sort_values("cv_rmse_mean"), fitted


def tune_gradient_boosting(preprocessor, X_train, y_train):
    pipe = Pipeline(
        [
            ("preprocess", preprocessor),
            ("model", GradientBoostingRegressor(random_state=RANDOM_STATE)),
        ]
    )
    param_grid = {
        "model__n_estimators": [260, 420, 520],
        "model__learning_rate": [0.035, 0.06],
        "model__max_depth": [2, 3],
        "model__min_samples_leaf": [5, 8],
        "model__subsample": [0.85],
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        pipe,
        param_grid=param_grid,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        return_train_score=True,
    )
    search.fit(X_train, y_train)
    results = pd.DataFrame(search.cv_results_)
    results["mean_test_rmse"] = -results["mean_test_score"]
    results["std_test_rmse"] = results["std_test_score"]
    return search, results.sort_values("rank_test_score")


def plot_model_outputs(selection, tune_results, final_model, X_train, X_test, y_train, y_test, out_dir):
    plt.figure(figsize=(9.5, 5.2))
    ordered = selection.sort_values("cv_rmse_mean")
    sns.barplot(data=ordered, x="cv_rmse_mean", y="model", color="#40798C")
    plt.title("Model Comparison by 5-Fold Cross-Validated RMSE")
    plt.xlabel("CV RMSE (kWh, lower is better)")
    plt.ylabel("Model")
    save_plot(out_dir / "09_model_comparison.png")

    pivot = tune_results.pivot_table(
        index="param_model__n_estimators",
        columns="param_model__learning_rate",
        values="mean_test_rmse",
        aggfunc="min",
    )
    plt.figure(figsize=(8, 5.2))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlGnBu_r")
    plt.title("Tuning Surface: Gradient Boosting RMSE")
    plt.xlabel("Learning rate")
    plt.ylabel("Number of estimators")
    save_plot(out_dir / "10_tuning_heatmap.png")

    y_pred = final_model.predict(X_test)
    test_metrics = metrics_dict(y_test, y_pred)

    plt.figure(figsize=(7, 6.5))
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.62, s=28, color="#D1495B", edgecolor=None)
    low, high = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    plt.plot([low, high], [low, high], linestyle="--", color="#1D3557", linewidth=1.5)
    plt.title("Final Model: Predicted vs Actual Energy Use")
    plt.xlabel("Actual monthly energy (kWh)")
    plt.ylabel("Predicted monthly energy (kWh)")
    save_plot(out_dir / "11_predicted_vs_actual.png")

    residuals = y_test - y_pred
    plt.figure(figsize=(8.8, 5.2))
    sns.scatterplot(x=y_pred, y=residuals, alpha=0.62, s=28, color="#6A994E", edgecolor=None)
    plt.axhline(0, linestyle="--", color="#1D3557", linewidth=1.4)
    plt.title("Residual Plot for Final Model")
    plt.xlabel("Predicted monthly energy (kWh)")
    plt.ylabel("Residual: actual - predicted (kWh)")
    save_plot(out_dir / "12_residuals.png")

    perm = permutation_importance(
        final_model,
        X_test,
        y_test,
        n_repeats=12,
        random_state=RANDOM_STATE,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    feature_importance = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    top = feature_importance.head(14).iloc[::-1]
    plt.figure(figsize=(9, 6.2))
    plt.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#277DA1")
    plt.title("Permutation Feature Importance for Final Model")
    plt.xlabel("Increase in RMSE when feature is permuted")
    plt.ylabel("Feature")
    save_plot(out_dir / "13_feature_importance.png")

    return test_metrics, feature_importance


def create_preprocessed_dataset(df, output_path):
    clean = add_features(df)
    numeric_cols, ordinal_cols, categorical_cols = get_columns(clean)
    feature_cols = [c for c in clean.columns if c not in [TARGET, ID_COL]]

    for col in numeric_cols:
        clean[col] = clean[col].fillna(clean[col].median())
        q01, q99 = clean[col].quantile([0.01, 0.99])
        clean[col] = clean[col].clip(q01, q99)
    for col in ordinal_cols + categorical_cols:
        clean[col] = clean[col].fillna(clean[col].mode(dropna=True)[0])

    clean["Insulation_Ordinal"] = clean["Insulation_Rating"].map({v: i + 1 for i, v in enumerate(INSULATION_ORDER)})
    clean.to_csv(output_path, index=False)
    return clean, feature_cols


def write_notebook(path):
    import nbformat as nbf

    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell("# Smart City Building Energy Footprint ML Project\n\nThis notebook mirrors the reproducible source pipeline in `src/smart_city_energy_ml.py`. Run the script first to regenerate all figures, tables, models, and cleaned data."),
        nbf.v4.new_code_cell("import pandas as pd\nfrom pathlib import Path\n\nDATA = Path('/Users/sathwik/Desktop/SEM 3/ML/Smart_City_Energy_Dataset.xlsx')\ndf = pd.read_excel(DATA, sheet_name='Dataset')\ndf.head()"),
        nbf.v4.new_code_cell("df.info()\ndf.describe(include='all').T"),
        nbf.v4.new_code_cell("from IPython.display import Image, display\nfor fig in ['02_target_distribution.png','05_correlation_heatmap.png','09_model_comparison.png','11_predicted_vs_actual.png','13_feature_importance.png']:\n    display(Image(filename=f'outputs/figures/{fig}'))"),
        nbf.v4.new_code_cell("metrics = pd.read_csv('outputs/tables/model_selection_metrics.csv')\nmetrics"),
        nbf.v4.new_code_cell("pd.read_csv('outputs/tables/final_test_metrics.csv')"),
    ]
    nbf.write(nb, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw_dataset.csv")
    parser.add_argument("--output-root", default="outputs")
    args = parser.parse_args()

    os.environ.setdefault("MPLCONFIGDIR", str(Path(args.output_root) / ".matplotlib"))
    output_root = Path(args.output_root)
    ensure_dirs(output_root)
    fig_dir = output_root / "figures"
    table_dir = output_root / "tables"
    model_dir = output_root / "models"

    df, dictionary = load_data(args.input)
    engineered = add_features(df)
    numeric_cols, ordinal_cols, categorical_cols = get_columns(engineered)
    X = engineered.drop(columns=[TARGET, ID_COL])
    y = engineered[TARGET]

    corr = plot_eda(engineered, fig_dir)
    outliers = iqr_outliers(engineered, ["Floor_Area_sqm", "Num_Occupants", "Avg_Appliance_Age_Yrs", TARGET])
    outliers.to_csv(table_dir / "outlier_summary.csv", index=False)

    target_corr = corr[TARGET].drop(TARGET).sort_values(ascending=False)
    target_corr.rename("correlation_with_target").to_csv(table_dir / "target_correlations.csv")

    categorical_summary = []
    for col in ["Building_Type", "HVAC_Type", "Insulation_Rating", "District", "Neighborhood_Income_Level", "Solar_Panels"]:
        temp = (
            engineered.groupby(col, dropna=False)[TARGET]
            .agg(["count", "mean", "median", "std"])
            .reset_index()
            .rename(columns={col: "category"})
        )
        temp.insert(0, "feature", col)
        categorical_summary.append(temp)
    pd.concat(categorical_summary, ignore_index=True).to_csv(table_dir / "categorical_energy_summary.csv", index=False)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor(numeric_cols, ordinal_cols, categorical_cols)
    models = make_models(preprocessor)
    learning_summary = plot_learning_curves(models, X_train, y_train, fig_dir)
    learning_summary.to_csv(table_dir / "learning_curve_summary.csv", index=False)

    selection, fitted = model_selection(models, X_train, y_train)
    selection.to_csv(table_dir / "model_selection_metrics.csv", index=False)

    search, tune_results = tune_gradient_boosting(
        build_preprocessor(numeric_cols, ordinal_cols, categorical_cols), X_train, y_train
    )
    tune_results.to_csv(table_dir / "tuning_results.csv", index=False)
    final_model = search.best_estimator_
    test_metrics, importance = plot_model_outputs(selection, tune_results, final_model, X_train, X_test, y_train, y_test, fig_dir)

    train_pred = final_model.predict(X_train)
    train_metrics = metrics_dict(y_train, train_pred)
    final_metrics = pd.DataFrame(
        [
            {"split": "train", **train_metrics},
            {"split": "test", **test_metrics},
        ]
    )
    final_metrics.to_csv(table_dir / "final_test_metrics.csv", index=False)
    importance.to_csv(table_dir / "feature_importance.csv", index=False)

    predictions = X_test.copy()
    predictions[ID_COL] = df.loc[X_test.index, ID_COL]
    predictions["Actual_Monthly_Energy_kWh"] = y_test
    predictions["Predicted_Monthly_Energy_kWh"] = final_model.predict(X_test)
    predictions["Residual_kWh"] = predictions["Actual_Monthly_Energy_kWh"] - predictions["Predicted_Monthly_Energy_kWh"]
    predictions[[ID_COL, "Actual_Monthly_Energy_kWh", "Predicted_Monthly_Energy_kWh", "Residual_kWh"]].to_csv(
        table_dir / "test_predictions.csv", index=False
    )

    clean, feature_cols = create_preprocessed_dataset(df, Path("data") / "Smart_City_Energy_Preprocessed.csv")
    dictionary.to_csv(table_dir / "data_dictionary.csv", index=False)
    clean.describe(include="all").transpose().to_csv(table_dir / "preprocessed_describe.csv")
    df.isna().sum().rename("missing_count").to_csv(table_dir / "missing_counts.csv")

    joblib.dump(final_model, model_dir / "final_gradient_boosting_model.joblib")
    write_notebook(Path("SmartCity_Energy_Final_Project.ipynb"))

    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "target": TARGET,
        "best_model": "Gradient Boosting",
        "best_params": search.best_params_,
        "best_cv_rmse": float(-search.best_score_),
        "test_metrics": {k: float(v) for k, v in test_metrics.items()},
        "train_metrics": {k: float(v) for k, v in train_metrics.items()},
        "top_positive_correlations": target_corr.head(3).round(4).to_dict(),
        "top_negative_correlations": target_corr.tail(3).round(4).to_dict(),
        "missing_counts": df.isna().sum().astype(int).to_dict(),
        "outlier_summary": outliers.to_dict(orient="records"),
        "feature_engineering": [
            "Building_Age_Yrs",
            "Area_per_Floor_sqm",
            "Occupants_per_100sqm",
            "Temp_Deviation_C",
            "Glass_Load_Index",
            "Smart_Device_Density",
        ],
        "clean_dataset": "data/Smart_City_Energy_Preprocessed.csv",
    }
    (output_root / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
