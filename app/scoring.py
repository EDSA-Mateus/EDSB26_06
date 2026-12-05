"""From user inputs to one analysed row per customer (no interface code).

Reads the inputs (form or CSV), checks them, predicts and analyses with src.decision.
"""

import pandas as pd

from src import decision
from app.settings import COST, HORIZON_MONTHS, SUCCESS_PCT


class InputError(ValueError):
    """The inputs cannot be scored. The message is shown to the user as it is."""


def customer_from_form(values, art):
    """One-row table from the values of the 'Single customer' form, in input_columns order."""
    if any(v is None or v == "" for v in values):
        raise InputError("Please fill in all the customer fields.")
    return pd.DataFrame([dict(zip(art.input_columns, values))])


def customers_from_csv(path, art):
    """Read a customer CSV. Returns (inputs table, Customer IDs or None)."""
    df = pd.read_csv(path, keep_default_na=False)  # keeps the text "None" as text
    check_inputs(df, art)  # columns, numbers, categories
    for col in art.ranges:
        df[col] = pd.to_numeric(df[col])

    df = df.reset_index(drop=True)
    ids = df["Customer ID"] if "Customer ID" in df.columns else None
    return df[art.input_columns], ids


def check_inputs(df_inputs, art):
    """Raise InputError listing every problem found in the inputs."""
    problems = decision.validate_inputs(df_inputs, art.config)
    if problems:
        raise InputError(" | ".join(problems))


def score_customers(df_inputs, art):
    """Check, predict and analyse: one row per customer with probability, value, gain, type and action."""
    check_inputs(df_inputs, art)
    prob_raw = decision.predict_probabilities(
        df_inputs, art.model, art.saved, art.config
    )
    return decision.analyze(
        df_inputs,
        prob_raw,
        art.calibrator,
        art.threshold,
        art.monthly_cutoff,
        COST,
        SUCCESS_PCT,
        HORIZON_MONTHS,
    )
