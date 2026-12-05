"""What each tab does, from its inputs to everything it shows (no interface code).

Each function is one full use of the app:
    analyze_customer : form values           -> recommendation text + chart
    analyze_list     : CSV file + budget     -> campaign text + chart + table + CSV to download
"""

import tempfile

from app import campaign, charts, texts
from app.scoring import InputError, customer_from_form, customers_from_csv, score_customers
from app.settings import COST, HORIZON_MONTHS, SUCCESS_PCT


def analyze_customer(values, art):
    """Single customer: recommendation text and where the customer sits in the matrix."""
    df = customer_from_form(values, art)
    row = score_customers(df, art).iloc[0]

    text = texts.customer_summary(row, COST, SUCCESS_PCT, HORIZON_MONTHS)
    figure = charts.customer_figure(
        row,
        art.reference["prob"],
        art.reference["monthly"],
        art.p_cutoff,
        art.monthly_cutoff,
        HORIZON_MONTHS,
    )
    return text, figure


def analyze_list(csv_path, budget, art):
    """Customer list: campaign summary, matrix, ranked table and the table as a CSV file."""
    if csv_path is None:
        raise InputError("Please upload a CSV file.")
    if budget is None or budget < 1:
        raise InputError("Enter how many customers the team can contact (at least 1).")

    inputs, ids = customers_from_csv(csv_path, art)
    t = score_customers(inputs, art)
    k = campaign.list_kpis(t, budget, COST, SUCCESS_PCT)

    table = campaign.list_table(t, ids, k)
    text = texts.list_summary(k, COST, SUCCESS_PCT, budget)
    figure = charts.list_figure(
        t, art.p_cutoff, art.monthly_cutoff, HORIZON_MONTHS, k["contact_indices"]
    )
    return text, figure, table, save_table(table)


def save_table(table):
    """Write the ranked table to a temporary CSV for the download button, and return its path."""
    out_file = tempfile.NamedTemporaryFile(
        delete=False, suffix=".csv", prefix="customers_by_priority_"
    )
    table.to_csv(out_file.name, index=False, encoding="utf-8-sig")
    return out_file.name


def about(art):
    """Text of the 'How to read the results' tab."""
    return texts.about_text(
        art.p_cutoff,
        art.monthly_cutoff,
        art.test_metrics,
        COST,
        SUCCESS_PCT,
        HORIZON_MONTHS,
    )
