"""Campaign for a list of customers: who to contact within the budget, and what it is worth."""

import numpy as np
import pandas as pd

from app.settings import CURRENCY


def list_kpis(t, budget, cost, success_pct):
    """Financial-impact and prioritization metrics for a list of customers."""
    success = success_pct / 100
    worthwhile = t[t["expected_gain"] > 0].sort_values("expected_gain", ascending=False)
    to_contact = worthwhile.head(int(budget))
    n_contact = len(to_contact)

    total_cost = n_contact * cost
    protected_revenue = float(
        (to_contact["churn_prob"] * success * to_contact["value_at_risk"]).sum()
    )
    net_gain = float(to_contact["expected_gain"].sum())
    expected_churners = float(t["churn_prob"].sum())

    return {
        "n_customers": len(t),
        "n_high_risk": int(t["high_risk"].sum()),
        "n_worthwhile": len(worthwhile),
        "n_to_contact": n_contact,
        "total_cost": total_cost,
        "protected_revenue": protected_revenue,
        "net_gain": net_gain,
        "roi": net_gain / total_cost if total_cost > 0 else 0.0,
        "expected_churners": expected_churners,
        "coverage": (
            float(to_contact["churn_prob"].sum()) / expected_churners
            if expected_churners > 0
            else 0.0
        ),
        "random_gain": n_contact * float(t["expected_gain"].mean()),
        "contact_indices": list(to_contact.index),
    }


def list_table(t, ids, k):
    """Final table to display: from the most worthwhile customer to contact to the least."""
    order = t.sort_values("expected_gain", ascending=False)
    priority = {
        idx: i + 1
        for i, idx in enumerate(
            [i for i in order.index if order.loc[i, "expected_gain"] > 0]
        )
    }
    inside = set(k["contact_indices"])

    out = pd.DataFrame(index=order.index)
    if ids is not None:
        out["Customer ID"] = np.asarray(ids)[order.index]
    out["Priority"] = [priority.get(i, "-") for i in order.index]
    out["Contact (within budget)"] = [
        "Yes" if i in inside else "No" for i in order.index
    ]
    out["Churn probability (%)"] = (order["churn_prob"] * 100).round(1)
    out[f"Value at risk ({CURRENCY})"] = order["value_at_risk"].round(0)
    out[f"Expected gain ({CURRENCY})"] = order["expected_gain"].round(0)
    out["Customer type"] = order["customer_type"]
    out["Recommended action"] = order["action"]
    return out.reset_index(drop=True)
