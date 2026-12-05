"""Helper functions for the final model notebook (04_testing.ipynb)."""

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

from src import feature_engineer as fe


def make_model(y, params, seed):
    """Same model everywhere; scale_pos_weight is computed on the data it is fitted on."""
    spw = (y == 0).sum() / (y == 1).sum()
    return XGBClassifier(**params, scale_pos_weight=spw, random_state=seed,
                         eval_metric="logloss", n_jobs=-1)


def engineer(X_fit, X_apply=None):
    """feature_engineer fitted on X_fit; optionally applied (without re-learning) to X_apply."""
    with warnings.catch_warnings():  # the 'All-NaN slice' warning is about a column that is not kept
        warnings.simplefilter("ignore", RuntimeWarning)
        X_fit_fe, saved_ = fe.feature_engineer(X_fit)
        if X_apply is None:
            return X_fit_fe, saved_
        X_apply_fe, _ = fe.feature_engineer(X_apply, saved=saved_)
    return X_fit_fe, saved_, X_apply_fe[X_fit_fe.columns]


def summary_metrics(y, prob, threshold):
    """AUC, precision, recall, base rate and size, as shown in the app's 'How to read the results' tab."""
    pred = prob >= threshold
    return {"auc": float(roc_auc_score(y, prob)), "precision": float(precision_score(y, pred)),
            "recall": float(recall_score(y, pred)), "base_rate": float(np.mean(y)), "n": int(len(y))}


def same(a, b):
    """True if two columns hold the same values (numeric compared with tolerance, the rest as text)."""
    if pd.api.types.is_numeric_dtype(b):
        return np.allclose(pd.to_numeric(a, errors="coerce"), b, equal_nan=True)
    return (a.astype(str).to_numpy() == b.astype(str).to_numpy()).all()
