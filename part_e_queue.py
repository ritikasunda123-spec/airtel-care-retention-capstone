"""Compare urgency-only and risk-aware escalation queues."""
import json

import pandas as pd

URGENCY = {"urgent": 0, "normal": 1, "low": 2}
RISK = {"High": 0, "Medium": 1, "Low": 2}
QUEUE_COLS = ["ticket_id", "subscriber_id", "urgency", "issue_type",
              "risk_band", "churn_probability"]


def churn_rate(queue, churned):
    subs = set(queue["subscriber_id"])
    return float(churned.loc[churned["subscriber_id"].isin(subs), "churned"].mean())


def main():
    accepted = pd.read_csv("outputs/extraction_results.csv", dtype=str, keep_default_na=False)
    accepted = accepted[accepted["status"] == "accepted"].copy()
    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv")

    rows = accepted.merge(tickets[["ticket_id", "subscriber_id", "created_at"]],
                          on="ticket_id", how="left")
    rows = rows.merge(scores, on="subscriber_id", how="left")
    rows["urgency_rank"] = rows["urgency"].map(URGENCY)
    rows["risk_rank"] = rows["risk_band"].map(RISK)
    rows = rows.sort_values(["urgency_rank", "created_at", "ticket_id"], kind="stable")
    urgency_only = rows.head(25)
    risk_aware = rows.sort_values(
        ["urgency_rank", "risk_rank", "created_at", "ticket_id"], kind="stable").head(25)
    risk_aware[QUEUE_COLS].to_csv("outputs/priority_queue.csv", index=False)

    churned = features[["subscriber_id", "churned"]].drop_duplicates("subscriber_id")
    base_rate = float(churned["churned"].mean())
    u_subs, u_rate = len(set(urgency_only["subscriber_id"])), churn_rate(urgency_only, churned)
    r_subs, r_rate = len(set(risk_aware["subscriber_id"])), churn_rate(risk_aware, churned)
    evaluation = {
        "base_churn_rate": base_rate,
        "urgency_only_distinct_subscribers": u_subs,
        "urgency_only_churn_rate": u_rate,
        "risk_aware_distinct_subscribers": r_subs,
        "risk_aware_churn_rate": r_rate,
        "risk_aware_lift": r_rate / base_rate,
        "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)
    print(json.dumps(evaluation, indent=2))
    print(risk_aware[QUEUE_COLS].head().to_string(index=False))


if __name__ == "__main__":
    main()
