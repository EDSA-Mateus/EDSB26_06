"""Decision-matrix charts (risk x value) for one customer or a list of customers."""

import numpy as np
from matplotlib.figure import Figure

from app.settings import CURRENCY

COLORS = {
    "Prioritize": "#d62728",  # high risk, high value
    "Automate": "#ff7f0e",  # high risk, low value
    "Reward": "#1f77b4",  # low risk, high value
    "Monitor": "#7f7f7f",  # low risk, low value
}


def _base_matrix(p_cutoff, value_cutoff, ymax):
    """Create the empty risk x value chart, with cutoff lines and customer type labels."""
    fig = Figure(figsize=(7, 5.4))
    ax = fig.subplots()
    ax.axvline(p_cutoff, color="black", linestyle="--", linewidth=1)
    ax.axhline(value_cutoff, color="black", linestyle="--", linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Probability of leaving")
    ax.set_ylabel(f"Value at risk ({CURRENCY})")
    ax.xaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    corners = [
        ("Reward", 0.02, 0.97, "left", "top"),
        ("Prioritize", 0.98, 0.97, "right", "top"),
        ("Monitor", 0.02, 0.03, "left", "bottom"),
        ("Automate", 0.98, 0.03, "right", "bottom"),
    ]
    for name, x, y, ha, va in corners:
        ax.text(
            x,
            y,
            name,
            transform=ax.transAxes,
            ha=ha,
            va=va,
            fontsize=11,
            fontweight="bold",
            color=COLORS[name],
        )
    return fig, ax


def customer_figure(row, ref_prob, ref_monthly, p_cutoff, monthly_cutoff, horizon):
    """Plot one customer on the decision matrix, over the reference customers."""
    ref_value = np.asarray(ref_monthly) * horizon
    ymax = max(ref_value.max(), row["value_at_risk"]) * 1.08
    fig, ax = _base_matrix(p_cutoff, monthly_cutoff * horizon, ymax)
    ax.scatter(
        ref_prob,
        ref_value,
        s=10,
        color="lightgrey",
        alpha=0.6,
        label="Reference customers",
    )
    ax.scatter(
        [row["churn_prob"]],
        [row["value_at_risk"]],
        s=260,
        marker="*",
        color=COLORS[row["customer_type"]],
        edgecolor="black",
        zorder=5,
        label="This customer",
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        fontsize=8,
        frameon=False,
    )
    ax.set_title("Where this customer sits in the decision matrix")
    fig.tight_layout()
    return fig


def list_figure(t, p_cutoff, monthly_cutoff, horizon, contact_indices):
    """Plot a list of customers on the decision matrix, highlighting the ones to contact."""
    ymax = t["value_at_risk"].max() * 1.08
    fig, ax = _base_matrix(p_cutoff, monthly_cutoff * horizon, ymax)
    for ctype, color in COLORS.items():
        part = t[t["customer_type"] == ctype]
        ax.scatter(
            part["churn_prob"],
            part["value_at_risk"],
            s=14,
            color=color,
            alpha=0.6,
            label=f"{ctype} ({len(part)})",
        )
    contacted = t.loc[contact_indices]
    ax.scatter(
        contacted["churn_prob"],
        contacted["value_at_risk"],
        s=60,
        facecolors="none",
        edgecolors="black",
        linewidths=1,
        label=f"To contact ({len(contacted)})",
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=3,
        fontsize=8,
        frameon=False,
    )
    ax.set_title("Decision matrix of the customers in the list")
    fig.tight_layout()
    return fig
