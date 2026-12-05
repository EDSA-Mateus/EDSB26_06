"""Markdown texts shown in the app: one customer, a campaign, and how to read the results."""

from src.decision import DESCRIPTION
from app.settings import CURRENCY


def money(x):
    """Format a number as a currency string with no decimals, e.g. -$1,200."""
    sign = "-" if x < 0 else ""
    return f"{sign}{CURRENCY}{abs(x):,.0f}"


def customer_summary(row, cost, success_pct, horizon):
    """Build the Markdown recommendation for a single customer."""
    risk = "high" if row["high_risk"] else "low"
    gain = row["expected_gain"]
    if gain > 0:
        why = f"Worth it: the expected return ({money(gain + cost)}) exceeds the cost of the action ({money(cost)})."
    else:
        why = f"Not worth it: the expected return ({money(gain + cost)}) does not cover the cost of the action ({money(cost)})."

    return (
        f"## Recommendation: {row['action']}\n\n"
        f"| | |\n|---|---|\n"
        f"| Probability of leaving | **{row['churn_prob']:.0%}** ({risk} risk) |\n"
        f"| Value at risk ({horizon:g} months) | {money(row['value_at_risk'])} |\n"
        f"| Expected gain after costs | **{money(gain)}** |\n"
        f"| Customer type | {row['customer_type']} ({DESCRIPTION[row['customer_type']]}) |\n\n"
        f"{why}\n\n"
        f"*Estimate based on the assumptions in use (cost {money(cost)}, "
        f"{success_pct:g}% success rate of the action).*"
    )


def list_summary(k, cost, success_pct, budget):
    """Build the Markdown summary of a campaign from the list metrics."""
    if k["n_to_contact"] == 0:
        return (
            "## Result\n\nWith these assumptions, **no customer is worth the cost** of being contacted. "
            "Try lowering the cost of the action or raising its success rate."
        )

    vs_random = k["net_gain"] - k["random_gain"]
    limit = ""
    if k["n_worthwhile"] > k["n_to_contact"]:
        limit = (
            f" Another **{k['n_worthwhile'] - k['n_to_contact']}** customers would also be worth contacting, "
            f"but they fall outside the limit of {int(budget)} contacts."
        )
    return (
        f"## Campaign result\n\n"
        f"**{k['n_customers']}** customers were analyzed; **{k['n_high_risk']}** are at high risk of leaving.\n\n"
        f"**Recommendation:** contact the top **{k['n_to_contact']}** customers of the list (the ones with the highest return).{limit}\n\n"
        f"| Metric | Value |\n|---|---|\n"
        f"| Campaign cost | {money(k['total_cost'])} |\n"
        f"| Expected protected revenue | {money(k['protected_revenue'])} |\n"
        f"| **Expected net gain** | **{money(k['net_gain'])}** |\n"
        f"| Net gain per {CURRENCY}1 spent | {CURRENCY}{k['roi']:.2f} |\n"
        f"| Expected departures caught by the campaign | {k['coverage']:.0%} of the expected total |\n"
        f"| Gain if we contacted the same number at random | {money(k['random_gain'])} |\n\n"
        f"Choosing customers with the model earns **{money(vs_random)}** more than choosing them at random.\n\n"
        f"*Estimates based on the assumptions in use (cost {money(cost)} per customer, "
        f"{success_pct:g}% success rate of the action).*"
    )


def about_text(threshold_cal, monthly_cutoff, m, cost, success_pct, horizon):
    """Build the Markdown text that explains how to read the results."""
    return f"""
## How to read the results

**What the model does.** It estimates the probability that a customer leaves, based on contract, billing and
usage data. It was evaluated on {m['n']} customers it had never seen: out of every 10 customers it flags as
**high risk**, about **{m['precision'] * 10:.0f}** actually leave, and it catches about **{m['recall']:.0%}** of all customers who leave
(the real departure rate is {m['base_rate']:.0%}).

**The decision matrix.** Each customer falls into one of four types, depending on risk and value, and each type
has its own recommended action:

| | Low value | High value (monthly charge ≥ median) |
|---|---|---|
| **High risk** (probability above the model cutoff, {threshold_cal:.0%}) | **Automate**: sequence emailing at a residual cost | **Prioritize**: contact immediately with the best offer |
| **Low risk** | **Monitor**: follow customer metrics without being proactive | **Reward**: create loyalty programs to protect from competitors |

"High value" means a monthly charge equal to or above {money(monthly_cutoff)} (the median of the customers).
"High risk" means a probability of leaving above the model cutoff of {threshold_cal:.0%}.

**The recommendation.** For each customer the *expected return* is calculated:

> probability of leaving × probability that the action convinces the customer to stay × value at risk

and the *expected gain* is that return minus the cost of the action. For Prioritize, Automate and Reward customers the
action of their type is only recommended when the gain is positive; otherwise the recommendation is not to contact.
Monitor customers are never contacted proactively. The list is sorted by this gain, and not only by risk, because a customer with a very high risk but a
very low value may not be worth it.

**What you need to know.**
- The calculations use three example assumptions: contacting a customer costs {money(cost)}, the action convinces
  {success_pct:g}% of at-risk customers to stay, and retaining a customer protects {horizon:g} months of revenue. These are
  estimates and not company data; they should be replaced with the real values (they are in `app/settings.py`).
- The model identifies who is at risk of leaving, but it **does not measure who would accept an offer**. The success
  rate is an estimate; it should be tested in a pilot campaign before being used at scale.
- The value at risk uses the monthly charge, i.e. revenue and not profit.
- The data comes from a single quarter of customers in California; performance may differ in other contexts.
"""
