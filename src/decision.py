"""Decision engine shared by notebook 04 and the app: calibration, input checks, prediction and analysis.

No interface code here (texts, charts and Gradio live in the app/ folder), so notebook 04 can use
exactly the same functions the app uses.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# The four customer types of the matrix (risk x value)
DESCRIPTION = {
    "Prioritize": "high risk, high value",
    "Automate": "high risk, low value",
    "Reward": "low risk, high value",
    "Monitor": "low risk, low value",
}


def _logit(p):
    """Convert probabilities to log-odds, as a single-column array for the calibrator."""
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(prob_oof, y):
    """Learns, from predictions the model has not seen, the relation between the score and the real churn rate."""
    return LogisticRegression(C=1e6, max_iter=1000).fit(_logit(prob_oof), np.asarray(y))


def calibrate(calibrator, prob):
    """Convert raw model scores into calibrated churn probabilities."""
    return calibrator.predict_proba(_logit(prob))[:, 1]


NO_INTERNET_RAW = {"", "None", "none", "nan", "NaN", "NA", "N/A"}


def normalize_inputs(df_inputs, config):
    """Applies to raw inputs the same fix fe.preprocessing applies in training.

    In the raw data, customers without internet have Internet Type = "None", which pandas
    may read as missing. preprocessing replaces it with a label; that label was saved in
    config["no_internet_value"] by the notebook, so the app uses exactly the same one.
    """
    df = df_inputs.copy()
    label = config.get("no_internet_value")
    if label is not None and "Internet Type" in df.columns:
        col = df["Internet Type"]
        is_none = col.isna() | col.astype(str).str.strip().isin(NO_INTERNET_RAW)
        df["Internet Type"] = col.where(~is_none, label)
    return df


def validate_inputs(df_inputs, config):
    """Returns a list of problems (empty list = inputs are fine)."""
    problems = []
    missing = [c for c in config["input_columns"] if c not in df_inputs.columns]
    if missing:
        return [f"Missing columns: {missing}"]
    df_inputs = normalize_inputs(df_inputs, config)
    for col in config["ranges"]:
        values = pd.to_numeric(df_inputs[col], errors="coerce")
        if values.isna().any():
            problems.append(f"Missing or non-numeric values in '{col}'")
        elif col == "Tenure in Months" and (values < config["ranges"][col][0]).any():
            problems.append(
                f"'{col}' below {config['ranges'][col][0]:g}: the model was trained only on customers "
                "with more than 3 months of tenure (newer customers are analysed separately)"
            )
    for col, allowed in config["choices"].items():
        unknown = sorted(set(df_inputs[col].astype(str)) - set(map(str, allowed)))
        if unknown:
            problems.append(f"Unknown values in '{col}': {unknown} (allowed: {allowed})")
    return problems


def predict_probabilities(df_inputs, model, saved, config):
    """Raw model score for customers described only by config['input_columns'].

    The other columns that feature_engineer requires are filled with the typical
    training value (the final model does not use them).
    """
    from src.feature_engineer import feature_engineer  # same code as in training

    df_inputs = normalize_inputs(df_inputs, config)
    df_raw = pd.DataFrame([config["raw_defaults"]] * len(df_inputs))
    for col in config["input_columns"]:
        values = df_inputs[col].values
        if col in config["ranges"]:
            values = pd.to_numeric(values)
        df_raw[col] = values

    X_new, _ = feature_engineer(df_raw, saved=saved)  # uses saved: learns nothing new
    return model.predict_proba(X_new[config["features"]])[:, 1]


def analyze(
    df_inputs,
    prob_raw,
    calibrator,
    threshold,
    monthly_cutoff,
    cost,
    success_pct,
    horizon,
):
    """Returns one row per customer with risk, value, expected gain, customer type and recommended action."""
    success = success_pct / 100
    monthly = df_inputs["Monthly Charge"].to_numpy(dtype=float)
    prob_raw = np.asarray(prob_raw, dtype=float)

    t = pd.DataFrame(index=range(len(df_inputs)))
    t["churn_prob"] = calibrate(calibrator, prob_raw)
    t["value_at_risk"] = monthly * horizon
    t["expected_gain"] = t["churn_prob"] * success * t["value_at_risk"] - cost

    high_risk = prob_raw >= threshold
    high_value = monthly >= monthly_cutoff
    t["high_risk"] = high_risk
    t["customer_type"] = np.select(
        [high_risk & high_value, high_risk & ~high_value, ~high_risk & high_value],
        ["Prioritize", "Automate", "Reward"],
        default="Monitor",
    )

    worthwhile = t["expected_gain"] > 0
    t["action"] = np.select(
        [
            worthwhile & (t["customer_type"] == "Prioritize"),
            worthwhile & (t["customer_type"] == "Automate"),
            worthwhile & (t["customer_type"] == "Reward"),
            t["customer_type"] == "Monitor",
        ],
        [
            "Contact immediately with the best offer",
            "Sequence emailing at a residual cost",
            "Create loyalty programs to protect from competitors",
            "Follow customer metrics without being proactive",
        ],
        default="Do not contact (cost exceeds expected gain)",
    )
    return t
