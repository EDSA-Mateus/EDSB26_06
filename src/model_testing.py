import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import loguniform, randint, uniform
from sklearn import metrics
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier

# Silence unnecessary warnings
warnings.filterwarnings("ignore", message=r"(?s).*HF_TOKEN")
# torch and sdm are only imported when Kumo is actually used (see _kumo_backend),
# so the traditional models run without them.


OUTPUT_ROOT = Path.cwd() / "outputs" / "classification_models"

N_SPLITS = 5
SEED = 42
THRESHOLD = 0.5
SELECT_BY = "roc_auc"


TUNE_MODELS = {
    "Logistic Regression": True,
    "Random Forest": True,
    "XGBoost": True,
}
N_ITER = 20
INNER_SPLITS = 3
SEARCH_SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision"}


# Parameters for RandomizedSearchCV
LR_PARAMS = {
    "clf__C": loguniform(1e-3, 1e2),
}
RF_PARAMS = {
    "clf__n_estimators": [150, 300, 500],
    "clf__max_depth": [4, 6, 8, 12, 16, None],
    "clf__min_samples_leaf": randint(1, 21),
    "clf__max_features": ["sqrt", "log2", 0.5],
}
XGB_PARAMS = {
    "clf__n_estimators": randint(100, 501),
    "clf__learning_rate": loguniform(0.01, 0.3),
    "clf__max_depth": randint(2, 9),
    "clf__min_child_weight": randint(1, 11),
    "clf__subsample": uniform(0.6, 0.4),
    "clf__colsample_bytree": uniform(0.6, 0.4),
    "clf__reg_lambda": loguniform(0.1, 10),
}

METRIC_COLUMNS = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "log_loss",
    "brier",
]
GRAY = {"train": "#C0C0C0", "validation": "#808080"}


def fit_model(name, pipeline, param_dist, X_train, y_train):
    """Fit the pipeline, with a randomized search on the training fold if TUNE_MODELS[name]."""
    if not TUNE_MODELS.get(name, False):
        pipeline.fit(X_train, y_train)
        return pipeline, {}

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_dist,
        n_iter=N_ITER,
        scoring=SEARCH_SCORING[SELECT_BY],
        cv=StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SEED),
        random_state=SEED,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)

    best = {}
    for key, value in search.best_params_.items():
        value = value.item() if hasattr(value, "item") else value
        best[key.replace("clf__", "")] = (
            round(value, 4) if isinstance(value, float) else value
        )
    return search.best_estimator_, best


def run_logistic_regression(X_train, y_train, X_val):
    """Fit a Logistic Regression and return the train and validation probabilities and the best parameters."""
    pipeline = Pipeline(
        [
            ("scaler", MinMaxScaler()),  # fitted on the training fold only
            (
                "clf",
                LogisticRegression(
                    max_iter=2000, class_weight="balanced", random_state=SEED
                ),
            ),
        ]
    )
    model, best = fit_model(
        "Logistic Regression", pipeline, LR_PARAMS, X_train, y_train
    )
    return model.predict_proba(X_train)[:, 1], model.predict_proba(X_val)[:, 1], best


def run_random_forest(X_train, y_train, X_val):
    """Fit a Random Forest and return the train and validation probabilities and the best parameters."""
    pipeline = Pipeline(
        [
            ("scaler", MinMaxScaler()),
            (
                "clf",
                RandomForestClassifier(
                    class_weight="balanced", n_estimators=150, random_state=SEED
                ),
            ),
        ]
    )
    model, best = fit_model("Random Forest", pipeline, RF_PARAMS, X_train, y_train)
    return model.predict_proba(X_train)[:, 1], model.predict_proba(X_val)[:, 1], best


def run_xgboost(X_train, y_train, X_val):
    """Fit XGBoost, weighting the classes by their imbalance, and return the train and validation probabilities and the best parameters."""
    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    spw = neg / pos if pos > 0 else 1.0
    pipeline = Pipeline(
        [
            ("scaler", MinMaxScaler()),
            (
                "clf",
                XGBClassifier(
                    scale_pos_weight=spw,
                    random_state=SEED,
                    eval_metric="logloss",
                    n_jobs=1,
                ),
            ),
        ]
    )
    model, best = fit_model("XGBoost", pipeline, XGB_PARAMS, X_train, y_train)
    return model.predict_proba(X_train)[:, 1], model.predict_proba(X_val)[:, 1], best


def _kumo_backend():
    """Imported on demand so that the rest of the project does not need torch / sdm."""
    import torch
    import sdm

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch, sdm, device


def kumo_predict(
    X_context,
    y_context,
    X_query,
    target_col="Churn Value",
    size="small",
    num_estimators=4,
    seed=0,
):
    """Churn probability for X_query, using (X_context, y_context) as the labelled examples."""
    torch, sdm, device = _kumo_backend()
    kumo_model = sdm.models.KumoTabular(task="classification", size=size, device=device)

    context = X_context.reset_index(drop=True).copy()
    context[target_col] = np.asarray(y_context).astype(int)
    column_types = sdm.infer_stypes(context, overrides={target_col: "categorical"})

    context_table = sdm.TableTensor.from_pandas(
        df=context, stypes={c: column_types[c] for c in context.columns}, device=device
    )
    query = X_query.reset_index(drop=True)
    query_table = sdm.TableTensor.from_pandas(
        df=query, stypes={c: column_types[c] for c in query.columns}, device=device
    )

    with torch.inference_mode():
        output = kumo_model(
            x_context=context_table.drop_columns(target_col),
            y_context=context_table[:, target_col],
            x_query=query_table,
            num_estimators=num_estimators,
            generator=torch.Generator(device).manual_seed(seed),
        )

    out_df = output.to_pandas()
    col_name = 1 if 1 in out_df.columns else "1"
    return out_df[col_name].to_numpy()


def kumo_raw_view(df_preprocessed, drop_columns, target_col="Churn Value"):
    """Columns for Kumo WITHOUT feature engineering: the preprocessed raw table minus the
    target, leakage, identifier, constant and duplicated columns (drop_columns), and Zip Code
    (an identifier-like number; the area is still described by Population).
    No encoding, no scaling, no engineered features."""
    out = df_preprocessed.drop(
        columns=list(drop_columns) + ["Zip Code", target_col], errors="ignore"
    )
    leak = {
        "Churn Label",
        "Customer Status",
        "Churn Category",
        "Churn Reason",
        "Churn Score",
        "CLTV",
        "Satisfaction Score",
        target_col,
    }
    assert not leak & set(
        out.columns
    ), f"Leakage columns given to Kumo: {leak & set(out.columns)}"
    return out.reset_index(drop=True)


def kumo_cross_validation(
    views, y, n_splits=N_SPLITS, dataset_name="Kumo", file_name=None
):
    """Kumo on the same stratified folds as train_and_compare (same y order + same seed = same folds).

    views: {"model name": DataFrame} - e.g. Kumo on the raw columns and Kumo on the selected features.
    Returns (mean validation scores per model, per-fold scores). Validation only: see note above.
    """
    y = np.asarray(y).astype(int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    rows = []
    for fold, (train_idx, val_idx) in enumerate(
        skf.split(np.zeros(len(y)), y), start=1
    ):
        print(f"\n--- Fold {fold}/{n_splits} ---")
        for name, X in views.items():
            X = X.reset_index(drop=True)
            assert len(X) == len(y), f"{name}: {len(X)} rows but y has {len(y)}"
            t0 = time.time()
            p_val = kumo_predict(X.iloc[train_idx], y[train_idx], X.iloc[val_idx])
            row = {"fold": fold, "model": name, "dataset": "validation"}
            row.update(dict(zip(METRIC_COLUMNS, score_predictions(y[val_idx], p_val))))
            rows.append(row)
            print(
                f"{name:<32} validation {SELECT_BY} = {row[SELECT_BY]:.4f}  ({time.time() - t0:.1f}s)"
            )

    fold_results = pd.DataFrame(rows)
    results = (
        fold_results.groupby(["model", "dataset"], sort=False)[METRIC_COLUMNS]
        .mean()
        .reset_index()
    )

    print("\n" + results.round(3).to_string(index=False))
    return results.round(3), fold_results


def final_comparison(
    traditional_folds, kumo_folds, reference="XGBoost", out_name="Final comparison"
):
    """Validation scores of every model on the same folds, plus a fold-by-fold paired comparison
    against the reference model (a difference smaller than the fold-to-fold noise is not a real win).
    """
    folds = pd.concat(
        [traditional_folds[traditional_folds["dataset"] == "validation"], kumo_folds],
        ignore_index=True,
    )
    table = (
        folds.groupby("model")[METRIC_COLUMNS]
        .agg(["mean", "std"])
        .sort_values((SELECT_BY, "mean"), ascending=False)
    )
    summary = pd.DataFrame(
        {
            f"{m} (mean ± std)": table[(m, "mean")].map("{:.3f}".format)
            + " ± "
            + table[(m, "std")].map("{:.3f}".format)
            for m in [
                "roc_auc",
                "pr_auc",
                "log_loss",
                "brier",
                "recall",
                "precision",
                "f1",
            ]
        }
    )

    ref = folds[folds["model"] == reference].set_index("fold")
    paired = []
    for name, part in folds.groupby("model"):
        if name == reference:
            continue
        diff = (
            part.set_index("fold")[["roc_auc", "pr_auc"]] - ref[["roc_auc", "pr_auc"]]
        )
        paired.append(
            {
                "model": name,
                f"ROC AUC vs {reference} (mean diff)": round(diff["roc_auc"].mean(), 4),
                "folds where better (ROC AUC)": f"{int((diff['roc_auc'] > 0).sum())}/{len(diff)}",
                f"PR AUC vs {reference} (mean diff)": round(diff["pr_auc"].mean(), 4),
                "folds where better (PR AUC)": f"{int((diff['pr_auc'] > 0).sum())}/{len(diff)}",
            }
        )
    paired = pd.DataFrame(paired).set_index("model")

    out_dir = OUTPUT_ROOT / safe_name(out_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = go.Figure()
    means = table.xs("mean", axis=1, level=1)
    stds = table.xs("std", axis=1, level=1)
    for metric in ["roc_auc", "pr_auc"]:
        fig.add_trace(
            go.Bar(
                name=metric,
                y=means.index,
                x=means[metric],
                orientation="h",
                error_x={"type": "data", "array": stds[metric]},
                texttemplate="%{x:.3f}",
                textposition="outside",
                cliponaxis=False,
            )
        )
    fig.update_layout(
        title="Validation ROC AUC and PR AUC on the same 5 folds (bars = mean, whiskers = std over folds)",
        template="simple_white",
        barmode="group",
        height=420,
        yaxis={"autorange": "reversed"},
        xaxis={"range": [0, 1.1]},
    )
    fig.write_html(out_dir / "validation_comparison.html")
    fig.show()
    return summary, paired


def score_predictions(y, p):
    """The nine scores, in the order of METRIC_COLUMNS."""
    flagged = p >= THRESHOLD
    return [
        metrics.accuracy_score(y, flagged),
        metrics.balanced_accuracy_score(y, flagged),
        metrics.precision_score(y, flagged, zero_division=0),
        metrics.recall_score(y, flagged),
        metrics.f1_score(y, flagged, zero_division=0),
        metrics.roc_auc_score(y, p),
        metrics.average_precision_score(y, p),
        metrics.log_loss(y, p),
        metrics.brier_score_loss(y, p),
    ]


def safe_name(name):
    """Make a string safe to use as a folder name."""
    return re.sub(r'[<>:"/\\|?*]+', "_", str(name)).strip()


def plot_metrics(
    results, validation, best, dataset_name, n_splits, tuning_note, out_dir
):
    """One bar panel per metric, train vs validation, models sorted by validation score."""
    panels = METRIC_COLUMNS
    ranges = {panel: [0, 1.3] for panel in panels}
    ranges["log_loss"] = [0, results["log_loss"].max() * 1.3]
    names = {
        "accuracy": "Accuracy, threshold 0.5",
        "balanced_accuracy": "Balanced accuracy, threshold 0.5",
        "precision": "Precision, threshold 0.5",
        "recall": "Recall, threshold 0.5",
        "f1": "F1 score, threshold 0.5",
        "roc_auc": "ROC AUC",
        "pr_auc": "PR AUC (average precision)",
        "log_loss": "Log loss",
        "brier": "Brier score",
    }
    lower = ["log_loss", "brier"]
    panel_titles = []
    for p in panels:
        better = "lower is better" if p in lower else "higher is better"
        panel_titles.append(f"<b>{names[p]}</b><br>{p}, {better}")

    fig = make_subplots(
        rows=3,
        cols=3,
        shared_yaxes=True,
        subplot_titles=panel_titles,
        horizontal_spacing=0.25,
        vertical_spacing=0.09,
    )
    for i, panel in enumerate(panels):
        row, col = i // 3 + 1, i % 3 + 1
        for dataset, color in GRAY.items():
            part = results[results["dataset"] == dataset]
            bar = go.Bar(
                x=part[panel],
                y=part["model"],
                name=dataset,
                orientation="h",
                marker_color=color,
                texttemplate="%{x:.3f}",
                textposition="outside",
                textfont_size=10,
                constraintext="none",
                cliponaxis=False,
                showlegend=i == 0,
            )
            fig.add_trace(bar, row=row, col=col)
        fig.update_xaxes(range=ranges[panel], row=row, col=col)
    fig.update_xaxes(
        showticklabels=False,
        ticks="",
        showline=False,
        zeroline=True,
        zerolinecolor="black",
    )
    fig.update_yaxes(
        showticklabels=True,
        categoryorder="array",
        categoryarray=list(validation["model"]),
        autorange="reversed",
        ticks="",
        showline=False,
    )
    fig.update_annotations(font_size=12)

    chosen = validation[SELECT_BY].iloc[0]
    on_train = results.loc[
        (results["model"] == best) & (results["dataset"] == "train"), SELECT_BY
    ].iloc[0]
    title_lines = [
        f"<b>{best} had the best validation {SELECT_BY} ({chosen:.3f})"
        f" and scores {on_train:.3f} on train</b>",
        f"Telco customer churn models, {dataset_name}",
        f"<b>Nine scores</b> per model and set, sorted by validation {SELECT_BY};"
        " log_loss on its own scale",
        f"Stratified {n_splits}-fold cross-validation, every score is the mean over folds"
        f"{tuning_note}",
    ]
    fig.update_layout(
        title={
            "text": "<br>".join(title_lines),
            "x": 0.01,
            "y": 0.98,
            "yanchor": "top",
        },
        template="simple_white",
        font={"family": "Arial", "size": 11, "color": "black"},
        legend={"orientation": "h", "x": 0, "y": 1.04, "yanchor": "bottom"},
        height=1100,
        margin={"t": 150, "b": 20},
    )
    fig.write_html(out_dir / "classification-churn-metrics.html")
    fig.show()


def train_and_compare(
    df,
    target_col="Churn Value",
    dataset_name="dataset",
    file_name=None,
    n_splits=N_SPLITS,
    return_folds=False,
):
    """
    Compare models with stratified k-fold cross-validation.
    Returns a table with one row per model and set (train / validation), holding the
    mean of nine scores over the folds. Saves, in outputs/
    Traditional models only: Kumo is pre-trained and is evaluated separately (kumo_cross_validation).
    return_folds=True also returns the per-fold scores (for final_comparison).
    """
    print("\n" + "=" * 50)
    print(f" TESTING DATASET: {dataset_name}  (shape: {df.shape})")
    print("=" * 50)

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in the DataFrame.")

    y = (df[target_col] == 1).astype(int).to_numpy()
    X = df.drop(columns=[target_col]).reset_index(drop=True)

    # In case there are still features that are not encoded
    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        raise ValueError(f"These columns are not numeric/encoded yet: {non_numeric}")

    print(f"Baseline PR-AUC (overall churn rate): {y.mean():.4f}")

    out_dir = OUTPUT_ROOT / safe_name(file_name or dataset_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    models = {
        "Logistic Regression": run_logistic_regression,
        "Random Forest": run_random_forest,
        "XGBoost": run_xgboost,
    }

    tuned = [m for m in models if TUNE_MODELS.get(m, False)]
    if tuned:
        print(
            f"Randomized search ({N_ITER} combinations, {INNER_SPLITS}-fold, "
            f"scoring={SEARCH_SCORING[SELECT_BY]}) inside each fold for: {', '.join(tuned)}"
        )
        tuning_note = f"; tuned by random search inside each fold: {', '.join(tuned)}"
    else:
        tuning_note = ""

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    rows = []
    param_rows = []
    fold_preds = {name: {"train": [], "validation": []} for name in models}

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        print(f"\n--- Fold {fold}/{n_splits} ---")
        X_train = X.iloc[train_idx].reset_index(drop=True)
        X_val = X.iloc[val_idx].reset_index(drop=True)
        y_train, y_val = y[train_idx], y[val_idx]

        for name, run_model in models.items():
            t0 = time.time()
            p_train, p_val, best_params = run_model(X_train, y_train, X_val)
            elapsed = time.time() - t0

            for dataset, y_set, p in [
                ("train", y_train, p_train),
                ("validation", y_val, p_val),
            ]:
                row = {"fold": fold, "model": name, "dataset": dataset}
                row.update(dict(zip(METRIC_COLUMNS, score_predictions(y_set, p))))
                rows.append(row)
                fold_preds[name][dataset].append((y_set, p))
            print(
                f"{name:<22} validation {SELECT_BY} = {row[SELECT_BY]:.4f}  ({elapsed:.1f}s)"
            )
            if best_params:
                print(f"{'':<22} best params: {best_params}")
                param_rows.append(
                    {"fold": fold, "model": name, "best_params": str(best_params)}
                )

    fold_results = pd.DataFrame(rows)
    results = (
        fold_results.groupby(["model", "dataset"], sort=False)[METRIC_COLUMNS]
        .mean()
        .reset_index()
    )

    validation = results[results["dataset"] == "validation"].sort_values(
        SELECT_BY, ascending=False
    )
    best = validation["model"].iloc[0]

    print("\n" + results.round(3).to_string(index=False))
    print(f"\nBest model on validation {SELECT_BY}: {best}")
    print(f"Files saved in: {out_dir}")

    plot_metrics(
        results, validation, best, dataset_name, n_splits, tuning_note, out_dir
    )

    if return_folds:
        return results.round(3), fold_results
    return results.round(3)
