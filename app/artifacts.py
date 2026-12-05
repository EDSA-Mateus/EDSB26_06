"""Load, once, everything notebook 04 saved, and bundle it so the rest of the app can use it."""

from dataclasses import dataclass

import joblib

from src import decision
from app.settings import MODELS_DIR


@dataclass(frozen=True)
class Artifacts:
    """Read-only bundle of the saved model and the values the app needs from config.joblib."""

    model: object  # trained XGBoost
    saved: dict  # what feature_engineer learned on the training set
    config: dict  # everything notebook 04 saved in config.joblib

    threshold: float  # risk cut-off on the raw model score
    p_cutoff: float  # the same cut-off, as a real (calibrated) probability
    calibrator: object  # turns the raw score into a real probability
    input_columns: list  # raw columns the interface asks for
    defaults: dict  # typical training value of every raw column
    choices: dict  # allowed options of the categorical columns
    ranges: dict  # (min, max) of the numeric columns in the training set
    monthly_cutoff: float  # monthly charge from which a customer is "high value"
    reference: dict  # training customers, for the chart background
    test_metrics: dict  # performance on the test set, shown in the "How to read" tab


def load_artifacts(models_dir=MODELS_DIR):
    """Read the three files saved by notebook 04 and return them as one Artifacts bundle."""
    model = joblib.load(models_dir / "final_model.joblib")
    saved = joblib.load(models_dir / "feature_engineer_saved.joblib")
    config = joblib.load(models_dir / "config.joblib")

    return Artifacts(
        model=model,
        saved=saved,
        config=config,
        threshold=config["threshold"],
        p_cutoff=float(decision.calibrate(config["calibrator"], [config["threshold"]])[0]),
        calibrator=config["calibrator"],
        input_columns=config["input_columns"],
        defaults=config["raw_defaults"],
        choices=config["choices"],
        ranges=config["ranges"],
        monthly_cutoff=config["value_cutoff_monthly"],
        reference=config["reference"],
        test_metrics=config["test_metrics"],
    )
