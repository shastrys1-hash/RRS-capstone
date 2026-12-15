import json
import os
import pandas as pd


def main():
    os.makedirs("outputs", exist_ok=True)

    ext_df = pd.read_csv("outputs/extraction_results.csv")
    accepted = ext_df[ext_df["status"] == "accepted"].copy()

    tickets_df = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores_df = pd.read_csv("outputs/churn_scores.csv")[["subscriber_id", "churn_probability", "risk_band"]]
    features_df = pd.read_csv("outputs/subscriber_features.csv")[["subscriber_id", "churned"]]

    merged = (
        accepted.merge(tickets_df, on="ticket_id", how="inner")
        .merge(scores_df, on="subscriber_id", how="inner")
        .merge(features_df, on="subscriber_id", how="inner")
    )

    urgency_rank = {"urgent": 0, "normal": 1, "low": 2}
    band_rank = {"High": 0, "Medium": 1, "Low": 2}

    merged["urg_ord"] = merged["urgency"].map(urgency_rank)
    merged["band_ord"] = merged["risk_band"].map(band_rank)

    # 1. Urgency-only queue (top 25)
    q_urg = merged.sort_values(
        by=["urg_ord", "created_at", "ticket_id"],
        ascending=[True, True, True],
    ).head(25)

    # 2. Risk-aware queue (top 25)
    q_risk = merged.sort_values(
        by=["urg_ord", "band_ord", "created_at", "ticket_id"],
        ascending=[True, True, True, True],
    ).head(25)

    out_cols = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]
    q_risk[out_cols].to_csv("outputs/priority_queue.csv", index=False)

    base_churn_rate = round(float(features_df["churned"].mean()), 4)

    urg_subs = q_urg[["subscriber_id", "churned"]].drop_duplicates("subscriber_id")
    urg_distinct = int(len(urg_subs))
    urg_churn_rate = round(float(urg_subs["churned"].mean()), 4)

    risk_subs = q_risk[["subscriber_id", "churned"]].drop_duplicates("subscriber_id")
    risk_distinct = int(len(risk_subs))
    risk_churn_rate = round(float(risk_subs["churned"].mean()), 4)

    risk_lift = round(risk_churn_rate / base_churn_rate, 2)
    urg_low_tickets = int((q_urg["risk_band"] == "Low").sum())

    eval_dict = {
        "base_churn_rate": base_churn_rate,
        "urgency_only_distinct_subscribers": urg_distinct,
        "urgency_only_churn_rate": urg_churn_rate,
        "risk_aware_distinct_subscribers": risk_distinct,
        "risk_aware_churn_rate": risk_churn_rate,
        "risk_aware_lift": risk_lift,
        "urgency_only_low_band_tickets": urg_low_tickets,
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(eval_dict, f, indent=2)

    print("E5 Queue complete.")
    print("\nQueue Evaluation:\n", json.dumps(eval_dict, indent=2))
    print("\nTop 5 Priority Queue:\n", q_risk[out_cols].head(5).to_string(index=False))


if __name__ == "__main__":
    main()