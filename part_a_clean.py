import hashlib
import os
import random
import re
import json
import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import SCHEMA, run_validation

MISSING_TOKENS = {"", "NA", "null", "None"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_missing_str(s):
    return s.strip() in MISSING_TOKENS


def audit_subscribers(raw_df, valid_plans):
    rows_total = len(raw_df)
    exact_dups = int(raw_df.duplicated(keep="first").sum())
    after_exact = raw_df.drop_duplicates(keep="first")
    key_dups = int(after_exact.duplicated(subset=["subscriber_id"], keep="last").sum())

    missing_tenure = int(raw_df["tenure_months"].apply(is_missing_str).sum())
    missing_charges = int(raw_df["monthly_charges_inr"].apply(is_missing_str).sum())
    missing_calls = int(raw_df["support_calls_30d"].apply(is_missing_str).sum())
    missing_plan = int(raw_df["plan_id"].apply(is_missing_str).sum())

    contract_distinct = int(raw_df["contract"].nunique(dropna=False))
    city_distinct = int(raw_df["city"].nunique(dropna=False))

    tenure_num = pd.to_numeric(raw_df["tenure_months"].str.strip(), errors="coerce")
    tenure_out = int(((tenure_num.notna()) & ((tenure_num < 1) | (tenure_num > 72))).sum())

    charges_num = pd.to_numeric(raw_df["monthly_charges_inr"].str.strip(), errors="coerce")
    charges_non_pos = int(((charges_num.notna()) & (charges_num <= 0)).sum())

    total_num = pd.to_numeric(raw_df["total_billed_inr"].str.strip(), errors="coerce")
    valid_bill_mask = (
        tenure_num.notna()
        & (tenure_num >= 1)
        & (tenure_num <= 72)
        & charges_num.notna()
        & (charges_num > 0)
        & total_num.notna()
    )
    expected_total = (tenure_num * charges_num).round(2)
    billing_mismatch = int((valid_bill_mask & ((total_num - expected_total).abs() > 0.01)).sum())

    parsed_dates = pd.to_datetime(raw_df["signup_date"].str.strip(), errors="coerce")
    unparseable_dates = int(parsed_dates.isna().sum())

    plan_trimmed = raw_df["plan_id"].str.strip()
    unknown_plan = int((~raw_df["plan_id"].apply(is_missing_str) & ~plan_trimmed.isin(valid_plans)).sum())

    audit_rows = [
        ("rows", rows_total),
        ("exact_duplicate_rows", exact_dups),
        ("key_duplicate_rows_after_exact", key_dups),
        ("missing_tenure_months", missing_tenure),
        ("missing_monthly_charges_inr", missing_charges),
        ("missing_support_calls_30d", missing_calls),
        ("missing_plan_id", missing_plan),
        ("contract_distinct_raw", contract_distinct),
        ("city_distinct_raw", city_distinct),
        ("tenure_out_of_range", tenure_out),
        ("monthly_charges_not_positive", charges_non_pos),
        ("billing_total_mismatch", billing_mismatch),
        ("unparseable_signup_date", unparseable_dates),
        ("unknown_plan_id", unknown_plan),
    ]
    return pd.DataFrame(audit_rows, columns=["check", "value"])


def clean_pipeline(raw_df, valid_plans, raw_tickets, raw_usage):
    df = raw_df.copy()

    # Step 1: trim every column and collapse repeated inner spaces
    for col in df.columns:
        df[col] = df[col].apply(lambda x: re.sub(r"\s+", " ", str(x).strip()))

    # Step 2: turn "", NA, null, None into missing (np.nan) in all columns except cancellation_reason
    for col in df.columns:
        if col == "cancellation_reason":
            continue
        df[col] = df[col].replace(list(MISSING_TOKENS), np.nan)

    # Step 3: normalize name, phone, contract, city
    df["name"] = df["name"].apply(lambda x: x.title() if pd.notna(x) else x)
    df["phone"] = df["phone"].apply(
        lambda x: re.sub(r"\D", "", str(x))[-10:] if pd.notna(x) else x
    )

    def normalize_contract(val):
        if pd.isna(val):
            return val
        c = str(val).lower().replace(" ", "-")
        if c == "mnth-to-month":
            c = "month-to-month"
        return c

    df["contract"] = df["contract"].apply(normalize_contract)
    df["city"] = df["city"].apply(lambda x: x.title() if pd.notna(x) else x)

    # Step 4: drop exact duplicates (keep first), then deduplicate subscriber_id by latest last_updated (tie -> later in file)
    before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_duplicates_dropped = before_exact - len(df)

    df["_row_order"] = np.arange(len(df))
    df["_last_updated_dt"] = pd.to_datetime(df["last_updated"], errors="coerce")
    df = df.sort_values(by=["_last_updated_dt", "_row_order"], ascending=[True, True], na_position="first")
    before_key = len(df)
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").copy()
    stale_key_duplicates_dropped = before_key - len(df)
    df = df.sort_values(by="_row_order").drop(columns=["_row_order", "_last_updated_dt"]).reset_index(drop=True)

    # Step 5: reject rows whose plan_id is missing or not in plans.csv
    rejected_records = []
    keep_mask = []
    for _, row in df.iterrows():
        pid = row["plan_id"]
        if pd.isna(pid):
            rejected_records.append({"entity": "subscriber", "record_id": row["subscriber_id"], "reason": "missing_plan_id"})
            keep_mask.append(False)
        elif pid not in valid_plans:
            rejected_records.append({"entity": "subscriber", "record_id": row["subscriber_id"], "reason": "unknown_plan_id"})
            keep_mask.append(False)
        else:
            keep_mask.append(True)

    df = df[keep_mask].copy().reset_index(drop=True)
    rejected_subscribers = len(rejected_records)

    # Step 6: convert numeric columns; out-of-range tenure and non-positive monthly_charges become missing
    df["tenure_months"] = pd.to_numeric(df["tenure_months"], errors="coerce")
    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = np.nan

    df["monthly_charges_inr"] = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan

    df["support_calls_30d"] = pd.to_numeric(df["support_calls_30d"], errors="coerce")
    df["total_billed_inr"] = pd.to_numeric(df["total_billed_inr"], errors="coerce")
    df["retention_offer_declined"] = pd.to_numeric(df["retention_offer_declined"], errors="coerce").fillna(0).astype(int)
    df["churned"] = pd.to_numeric(df["churned"], errors="coerce").fillna(0).astype(int)

    # Step 7: impute and record *_imputed flags
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    tenure_median = df["tenure_months"].median()
    calls_median = df["support_calls_30d"].median()
    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].transform("median")

    df["tenure_months"] = df["tenure_months"].fillna(tenure_median)
    df["support_calls_30d"] = df["support_calls_30d"].fillna(calls_median)
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_medians)

    # Step 8: signup_date -> YYYY-MM-DD, unparseable -> "" and signup_date_invalid = True
    parsed_signup = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_signup.isna()
    df["signup_date"] = parsed_signup.dt.strftime("%Y-%m-%d").fillna("")

    # Step 9: billing_mismatch evaluated only where neither tenure nor charges were imputed
    neither_imputed = (~df["tenure_months_imputed"]) & (~df["monthly_charges_inr_imputed"])
    expected_billed = (df["tenure_months"] * df["monthly_charges_inr"]).round(2)
    df["billing_mismatch"] = neither_imputed & df["total_billed_inr"].notna() & ((df["total_billed_inr"] - expected_billed).abs() > 0.01)

    # Step 10: sort by subscriber_id, cast integer columns, write exact 19 columns
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    df["tenure_months"] = df["tenure_months"].round().astype(int)
    df["support_calls_30d"] = df["support_calls_30d"].round().astype(int)
    df["retention_offer_declined"] = df["retention_offer_declined"].astype(int)
    df["churned"] = df["churned"].astype(int)

    out_cols = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid",
    ]
    clean_subs = df[out_cols].copy()

    os.makedirs("data/clean", exist_ok=True)
    clean_subs.to_csv("data/clean/subscribers.csv", index=False)

    # Clean tickets
    valid_sub_ids = set(clean_subs["subscriber_id"])
    ticket_cols = [
        "ticket_id",
        "subscriber_id",
        "created_at",
        "category",
        "channel",
        "priority",
        "city",
        "agent_id",
        "resolution_hours",
        "text",
    ]
    clean_tickets_list = []
    rejected_tickets_count = 0
    for t in raw_tickets:
        if t["subscriber_id"] not in valid_sub_ids:
            rejected_records.append({"entity": "ticket", "record_id": t["ticket_id"], "reason": "orphan_subscriber"})
            rejected_tickets_count += 1
        else:
            row_copy = dict(t)
            parsed_ts = pd.to_datetime(row_copy["created_at"], errors="coerce")
            if pd.notna(parsed_ts):
                row_copy["created_at"] = parsed_ts.strftime("%Y-%m-%d %H:%M:%S")
            if row_copy.get("resolution_hours") is None:
                row_copy["resolution_hours"] = ""
            clean_tickets_list.append(row_copy)

    clean_tickets_df = pd.DataFrame(clean_tickets_list)[ticket_cols].sort_values("ticket_id").reset_index(drop=True)
    clean_tickets_df.to_csv("data/clean/tickets.csv", index=False)

    # Clean monthly_usage
    usage_df = raw_usage.copy()
    orphan_usage_mask = ~usage_df["subscriber_id"].isin(valid_sub_ids)
    for _, urow in usage_df[orphan_usage_mask].iterrows():
        rejected_records.append({
            "entity": "monthly_usage",
            "record_id": f"{urow['subscriber_id']}|{urow['month']}",
            "reason": "orphan_subscriber",
        })
    rejected_usage_count = int(orphan_usage_mask.sum())
    clean_usage_df = usage_df[~orphan_usage_mask].copy().reset_index(drop=True)
    clean_usage_df.to_csv("data/clean/monthly_usage.csv", index=False)

    os.makedirs("outputs", exist_ok=True)
    rejected_df = pd.DataFrame(rejected_records, columns=["entity", "record_id", "reason"])
    rejected_df.to_csv("outputs/rejected_rows.csv", index=False)

    log_data = {
        "exact_duplicates_dropped": int(exact_duplicates_dropped),
        "stale_key_duplicates_dropped": int(stale_key_duplicates_dropped),
        "rejected_subscribers": int(rejected_subscribers),
        "imputed_tenure_months": int(clean_subs["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean_subs["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean_subs["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean_subs["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean_subs["signup_date_invalid"].sum()),
        "subscribers_out": int(len(clean_subs)),
        "tickets_out": int(len(clean_tickets_df)),
        "usage_rows_out": int(len(clean_usage_df)),
        "rejected_tickets": int(rejected_tickets_count),
        "rejected_usage_rows": int(rejected_usage_count),
    }
    return clean_subs, log_data


def run_imputation_experiment(clean_subs):
    eligible = clean_subs[~clean_subs["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    n = len(eligible)
    rng = random.Random(7)
    sample_idx = set(rng.sample(range(n), 200))

    is_test = eligible.index.isin(sample_idx)
    train = eligible[~is_test]
    test = eligible[is_test].copy()

    actual = test["monthly_charges_inr"].to_numpy()

    pred_global_mean = train["monthly_charges_inr"].mean()
    mae_global_mean = float(np.mean(np.abs(actual - pred_global_mean)))

    pred_global_median = train["monthly_charges_inr"].median()
    mae_global_median = float(np.mean(np.abs(actual - pred_global_median)))

    plan_med_map = train.groupby("plan_id")["monthly_charges_inr"].median().to_dict()
    pred_plan_median = test["plan_id"].map(plan_med_map).to_numpy()
    mae_plan_median = float(np.mean(np.abs(actual - pred_plan_median)))

    exp_df = pd.DataFrame([
        {"strategy": "global_mean", "mae_inr": round(mae_global_mean, 4)},
        {"strategy": "global_median", "mae_inr": round(mae_global_median, 4)},
        {"strategy": "plan_median", "mae_inr": round(mae_plan_median, 4)},
    ])
    exp_df.to_csv("outputs/imputation_experiment.csv", index=False)
    return exp_df


def main():
    os.makedirs("outputs", exist_ok=True)
    plans_df = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    valid_plans = set(plans_df["plan_id"].str.strip())

    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    raw_usage = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)

    # Fetch and deduplicate tickets via Task 2 ingest
    api = MockTicketAPI()
    fetched_rows, _ = fetch_all(api, per_page=50, sleep=lambda s: None)
    seen = set()
    raw_tickets = []
    for r in fetched_rows:
        if r["ticket_id"] not in seen:
            seen.add(r["ticket_id"])
            raw_tickets.append(r)

    # Task 3: Audit report
    audit_df = audit_subscribers(raw_df, valid_plans)
    audit_df.to_csv("outputs/audit_report.csv", index=False)

    # Task 5 & 6: Two full runs in the same script to verify identical SHA-256
    _, _ = clean_pipeline(raw_df, valid_plans, raw_tickets, raw_usage)
    sha1 = sha256_file("data/clean/subscribers.csv")

    clean_subs, log_data = clean_pipeline(raw_df, valid_plans, raw_tickets, raw_usage)
    sha2 = sha256_file("data/clean/subscribers.csv")
    assert sha1 == sha2, f"Determinism check failed: {sha1} != {sha2}"

    log_data["sha256_run1"] = sha1
    log_data["sha256_run2"] = sha2
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=2)

    # Task 4: Schema validation on raw and clean records
    raw_records = raw_df.to_dict(orient="records")
    clean_records = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False).to_dict(orient="records")
    val_rows = run_validation(raw_records, "raw", SCHEMA) + run_validation(clean_records, "clean", SCHEMA)
    pd.DataFrame(val_rows).to_csv("outputs/validation_report.csv", index=False)

    # Task 7: Imputation experiment
    exp_df = run_imputation_experiment(clean_subs)

    print("Part A clean complete.")
    print("Clean log:", json.dumps(log_data, indent=2))
    print("\nImputation experiment:\n", exp_df.to_string(index=False))


if __name__ == "__main__":
    main()