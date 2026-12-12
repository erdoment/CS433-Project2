from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.svm import SVR
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (GridSearchCV, KFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr

#to be changed later when data uploaded
SRC_DIR = Path(__file__).resolve().parent


EGEMAPS_FILE = SRC_DIR.parent / "pre_processing_results" / "egemaps_combined.xlsx"
CAPE_FILE = SRC_DIR.parent / "pre_processing_results" / "cape_v_consensus.xlsx"

RATING_SUFFIX = "_z_consensus"
RATINGS = ["Breathiness", "Loudness", "Pitch", "Roughness", "Severity", "Strain"]
CAPE_COLS = [f"CAPE_{r}" for r in RATINGS]

OUTPUT_DIR = SRC_DIR.parent / "svr_results"
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_FOLDS = 5

N_PERM_REPEATS = 30

# RBF SVR hyperparameters to search
PARAM_GRID = {
    "svr__C": [0.1, 0.3, 1, 3, 10, 30, 100],
    "svr__gamma": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3],
    "svr__epsilon": [0.05, 0.1, 0.2, 0.4],
}


def load_data():
    egemaps = pd.read_excel(EGEMAPS_FILE).rename(columns={"speaker": "File"})
    cape = pd.read_excel(CAPE_FILE)

    rating_cols = {f"{r}{RATING_SUFFIX}": f"CAPE_{r}" for r in RATINGS}
    cape = cape[["File", *rating_cols]].rename(columns=rating_cols)

    df = egemaps.merge(cape, on="File", how="inner")

    feature_cols = [c for c in egemaps.columns if c != "File"]
    print(f"eGeMAPS speakers: {len(egemaps)} | CAPE-V speakers: {len(cape)} "
          f"| matched: {len(df)}")
    print(f"Features: {len(feature_cols)} | Ratings: {len(CAPE_COLS)}")

    if df[feature_cols + CAPE_COLS].isna().any().any():
        df = df.dropna(subset=feature_cols + CAPE_COLS).reset_index(drop=True)

    return df, feature_cols


def build_model():
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svr", SVR(kernel="rbf")),
    ])
    return GridSearchCV(
        pipe,
        param_grid=PARAM_GRID,
        scoring="neg_mean_squared_error",
        cv=KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
    )


def evaluate(y_true, y_pred):
    r_p = pearsonr(y_true, y_pred)[0] if len(y_true) > 2 else np.nan
    r_s = spearmanr(y_true, y_pred)[0] if len(y_true) > 2 else np.nan
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
        "Pearson": r_p,
        "Spearman": r_s,
    }


def fit_all_ratings(df, feature_cols):
    X = df[feature_cols].values
    idx_train, idx_test = train_test_split(
        np.arange(len(df)), test_size=TEST_SIZE,
        random_state=RANDOM_STATE, shuffle=True,
    )
    X_train, X_test = X[idx_train], X[idx_test]

    summary_rows = []
    importance_tables = {}
    models = {}
    test_predictions = {}

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    for rating in RATINGS:
        y = df[f"CAPE_{rating}"].values
        y_train, y_test = y[idx_train], y[idx_test]

        cv_pred = cross_val_predict(build_model(), X_train, y_train, cv=kf)
        cv_metrics = evaluate(y_train, cv_pred)

        search = build_model()
        search.fit(X_train, y_train)
        best_params = search.best_params_
        model = search.best_estimator_
        y_pred_test = model.predict(X_test)
        test_metrics = evaluate(y_test, y_pred_test)

        models[rating] = model
        test_predictions[rating] = (y_test, y_pred_test)

        perm = permutation_importance(
            model, X_test, y_test, scoring="neg_mean_squared_error",
            n_repeats=N_PERM_REPEATS, random_state=RANDOM_STATE, n_jobs=-1,
        )
        importance_tables[rating] = pd.DataFrame({
            "perm_importance": perm.importances_mean,
            "perm_std": perm.importances_std,
        }, index=feature_cols).sort_values("perm_importance", ascending=False)

        summary_rows.append({
            "Rating": rating,
            "C": best_params["svr__C"],
            "Gamma": best_params["svr__gamma"],
            "Epsilon": best_params["svr__epsilon"],
            "CV_MAE": cv_metrics["MAE"],
            "CV_RMSE": cv_metrics["RMSE"],
            "CV_R2": cv_metrics["R2"],
            "CV_Pearson": cv_metrics["Pearson"],
            "CV_Spearman": cv_metrics["Spearman"],
            "TEST_MAE": test_metrics["MAE"],
            "TEST_RMSE": test_metrics["RMSE"],
            "TEST_R2": test_metrics["R2"],
            "TEST_Pearson": test_metrics["Pearson"],
            "TEST_Spearman": test_metrics["Spearman"],
            "N_train": len(y_train),
            "N_test": len(y_test),
        })
        print(f"[{rating:12s}] CV R2={cv_metrics['R2']: .3f}  "
              f"TEST R2={test_metrics['R2']: .3f}  "
              f"TEST r={test_metrics['Pearson']: .3f}  "
              f"params={best_params}")

    summary = pd.DataFrame(summary_rows).set_index("Rating")
    return summary, importance_tables, models, test_predictions


def plot_predictions(test_predictions, summary):
    n = len(test_predictions)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(4 * ((n + 1) // 2), 8))
    axes = axes.flatten()
    for ax, (rating, (y_true, y_pred)) in zip(axes, test_predictions.items()):
        ax.scatter(y_true, y_pred, s=18, alpha=0.7, edgecolor="k", linewidth=0.3)
        lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        ax.plot(lims, lims, "r--", lw=1, label="y = x")
        ax.set_xlabel(f"Actual {rating} (z)")
        ax.set_ylabel(f"Predicted {rating}")
        m = summary.loc[rating]
        ax.set_title(f"{rating}\n"
                     f"TEST R²={m.TEST_R2:.2f}  r={m.TEST_Pearson:.2f}  "
                     f"MAE={m.TEST_MAE:.2f}", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
        ax.grid(alpha=0.3)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("SVR (RBF): predicted vs actual CAPE-V (held-out test)",
                 fontsize=12)
    fig.tight_layout()
    out = OUTPUT_DIR / "predicted_vs_actual.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    df, feature_cols = load_data()

    summary, importance_tables, models, test_predictions = fit_all_ratings(
        df, feature_cols
    )

    print("\nSummary (cross-validation and held-out test):")
    print(summary[["CV_R2", "CV_Pearson", "CV_Spearman", "CV_MAE", "CV_RMSE",
                   "TEST_R2", "TEST_Pearson", "TEST_Spearman",
                   "TEST_MAE", "TEST_RMSE",
                   "C", "Gamma", "Epsilon"]].round(3).to_string())

    with pd.ExcelWriter(OUTPUT_DIR / "svr_feature_importances.xlsx") as xw:
        for rating, table in importance_tables.items():
            table.to_excel(xw, sheet_name=rating, float_format="%.6f")
    print(f"Saved {OUTPUT_DIR / 'svr_feature_importances.xlsx'}")


    plot_predictions(test_predictions, summary)

    return summary, importance_tables, models


if __name__ == "__main__":
    summary, importance_tables, models = main()