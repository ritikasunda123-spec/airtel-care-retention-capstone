"""Audit, validate and clean the raw subscriber, ticket and usage exports."""
import hashlib
import json
import os
import random
import re

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import MISSING, SCHEMA, run_validation, safe_float, safe_int

SUB_COLS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
    "signup_date", "cancellation_reason", "retention_offer_declined",
    "churned", "tenure_months_imputed", "monthly_charges_inr_imputed",
    "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid",
]
TICKET_COLS = [
    "ticket_id", "subscriber_id", "created_at", "category", "channel",
    "priority", "city", "agent_id", "resolution_hours", "text",
]


def read_raw():
    return pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)


def is_placeholder(value):
    return str(value).strip() in MISSING


def audit(raw, plans):
    plan_ids = set(plans["plan_id"])
    tenure = pd.to_numeric(raw["tenure_months"].where(~raw["tenure_months"].map(is_placeholder)), errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"].where(~raw["monthly_charges_inr"].map(is_placeholder)), errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"], errors="coerce")
    in_range = tenure.between(1, 72)
    positive = charges > 0
    mismatch = (total != tenure * charges) & in_range & positive
    dates = pd.to_datetime(raw["signup_date"], errors="coerce", format="mixed")
    plan_clean = raw["plan_id"].str.strip()
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", int(raw.duplicated().sum())),
        ("key_duplicate_rows_after_exact", int(raw.drop_duplicates().duplicated("subscriber_id").sum())),
        ("missing_tenure_months", int(raw["tenure_months"].map(is_placeholder).sum())),
        ("missing_monthly_charges_inr", int(raw["monthly_charges_inr"].map(is_placeholder).sum())),
        ("missing_support_calls_30d", int(raw["support_calls_30d"].map(is_placeholder).sum())),
        ("missing_plan_id", int(raw["plan_id"].map(is_placeholder).sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", int((tenure.notna() & ~in_range).sum())),
        ("monthly_charges_not_positive", int((charges.notna() & ~positive).sum())),
        ("billing_total_mismatch", int(mismatch.sum())),
        ("unparseable_signup_date", int(dates.isna().sum())),
        ("unknown_plan_id", int((~plan_clean.map(is_placeholder) & ~plan_clean.isin(plan_ids)).sum())),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


def clean_subscribers(raw, plans):
    df = raw.copy()
    for col in df.columns:
        df[col] = df[col].str.strip().str.replace(r"\s+", " ", regex=True)

    raw_missing = {
        "tenure_months": df["tenure_months"].map(is_placeholder),
        "monthly_charges_inr": df["monthly_charges_inr"].map(is_placeholder),
        "support_calls_30d": df["support_calls_30d"].map(is_placeholder),
    }
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].mask(df[col].map(is_placeholder))

    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .replace("mnth-to-month", "month-to-month"))
    df["city"] = df["city"].str.title()

    for col, flag in raw_missing.items():
        df[col + "_raw_missing"] = flag
    exact_dropped = int(df.duplicated().sum())
    df = df.drop_duplicates(keep="first")
    before_stale = len(df)
    df = (df.sort_values(["subscriber_id", "last_updated"], kind="stable")
            .drop_duplicates("subscriber_id", keep="last"))
    stale_dropped = before_stale - len(df)
    df = df.reset_index(drop=True)

    plan_ids = set(plans["plan_id"])
    reject_mask = df["plan_id"].isna() | ~df["plan_id"].isin(plan_ids)
    rejected = []
    for _, row in df[reject_mask].iterrows():
        reason = "missing_plan_id" if pd.isna(row["plan_id"]) else "unknown_plan_id"
        rejected.append({"entity": "subscriber", "record_id": row["subscriber_id"], "reason": reason})
    df = df[~reject_mask].reset_index(drop=True)

    for col in ("tenure_months", "monthly_charges_inr", "support_calls_30d",
                "total_billed_inr", "retention_offer_declined", "churned"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    invalid = {
        "tenure_months": df["tenure_months"].isna() | ~df["tenure_months"].between(1, 72),
        "monthly_charges_inr": df["monthly_charges_inr"].isna() | (df["monthly_charges_inr"] <= 0),
        "support_calls_30d": df["support_calls_30d"].isna(),
    }
    for col, mask in invalid.items():
        df.loc[mask, col] = None
    imputed_flags = {col: df[col + "_raw_missing"] | invalid[col] for col in invalid}

    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_medians)

    dates = pd.to_datetime(df["signup_date"], errors="coerce", format="mixed")
    df["signup_date_invalid"] = dates.isna()
    df["signup_date"] = dates.dt.strftime("%Y-%m-%d").fillna("")

    no_imputation = ~(imputed_flags["tenure_months"] | imputed_flags["monthly_charges_inr"])
    df["billing_mismatch"] = no_imputation & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])

    for col in ("tenure_months", "support_calls_30d", "retention_offer_declined", "churned"):
        df[col] = df[col].astype(int)
    for col, flag in imputed_flags.items():
        df[col + "_imputed"] = flag.astype(bool)
    df = df[SUB_COLS].sort_values("subscriber_id").reset_index(drop=True)
    return df, rejected, exact_dropped, stale_dropped


def clean_tickets_and_usage(raw, clean_subs, rejected):
    tickets, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    tdf = pd.DataFrame(tickets, columns=TICKET_COLS[:-1] + ["resolution_hours", "text"])
    valid_subs = set(clean_subs["subscriber_id"])
    bad_tickets = ~tdf["subscriber_id"].isin(valid_subs)
    for sid in tdf.loc[bad_tickets, "subscriber_id"]:
        rejected.append({"entity": "ticket", "record_id": sid, "reason": "orphan_subscriber"})
    tdf = tdf[~bad_tickets].copy()
    tdf["created_at"] = pd.to_datetime(tdf["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    tdf["resolution_hours"] = tdf["resolution_hours"].map(lambda v: "" if pd.isna(v) else v)
    tdf = tdf[TICKET_COLS].sort_values("ticket_id").reset_index(drop=True)

    usage = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)
    bad_usage = ~usage["subscriber_id"].isin(valid_subs)
    for _, row in usage[bad_usage].iterrows():
        rejected.append({"entity": "monthly_usage",
                         "record_id": row["subscriber_id"] + "|" + row["month"],
                         "reason": "orphan_subscriber"})
    usage = usage[~bad_usage].sort_values(["subscriber_id", "month"]).reset_index(drop=True)
    return tdf, usage, int(bad_tickets.sum()), int(bad_usage.sum())


def imputation_experiment(clean_subs):
    eligible = clean_subs[~clean_subs["monthly_charges_inr_imputed"]].reset_index(drop=True)
    rng = random.Random(7)
    idx = rng.sample(range(len(eligible)), 200)
    truth = eligible.loc[idx, "monthly_charges_inr"].astype(float).to_numpy()
    remaining = eligible.drop(index=idx)
    global_mean = remaining["monthly_charges_inr"].mean()
    global_median = remaining["monthly_charges_inr"].median()
    plan_medians = remaining.groupby("plan_id")["monthly_charges_inr"].median()
    per_row_plan_median = eligible.loc[idx, "plan_id"].map(plan_medians).astype(float).to_numpy()
    result = [
        {"strategy": "global_mean", "mae_inr": round(float(abs(truth - global_mean).mean()), 2)},
        {"strategy": "global_median", "mae_inr": round(float(abs(truth - global_median).mean()), 2)},
        {"strategy": "plan_median", "mae_inr": round(float(abs(truth - per_row_plan_median).mean()), 2)},
    ]
    return pd.DataFrame(result, columns=["strategy", "mae_inr"])


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    raw = read_raw()
    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)

    audit(raw, plans).to_csv("outputs/audit_report.csv", index=False)
    hashes = []
    log = None
    for _ in range(2):
        clean_subs, rejected, exact_dropped, stale_dropped = clean_subscribers(raw, plans)
        clean_subs.to_csv("data/clean/subscribers.csv", index=False)
        hashes.append(sha256("data/clean/subscribers.csv"))
        clean_tickets, clean_usage, rej_tickets, rej_usage = clean_tickets_and_usage(raw, clean_subs, rejected)
        log = {
            "exact_duplicates_dropped": exact_dropped,
            "stale_key_duplicates_dropped": stale_dropped,
            "rejected_subscribers": sum(r["entity"] == "subscriber" for r in rejected),
            "imputed_tenure_months": int(clean_subs["tenure_months_imputed"].sum()),
            "imputed_monthly_charges_inr": int(clean_subs["monthly_charges_inr_imputed"].sum()),
            "imputed_support_calls_30d": int(clean_subs["support_calls_30d_imputed"].sum()),
            "billing_mismatch_flagged": int(clean_subs["billing_mismatch"].sum()),
            "signup_date_invalid_flagged": int(clean_subs["signup_date_invalid"].sum()),
            "subscribers_out": len(clean_subs),
            "tickets_out": len(clean_tickets),
            "usage_rows_out": len(clean_usage),
            "rejected_tickets": rej_tickets,
            "rejected_usage_rows": rej_usage,
        }
    clean_tickets.to_csv("data/clean/tickets.csv", index=False)
    clean_usage.to_csv("data/clean/monthly_usage.csv", index=False)
    pd.DataFrame(rejected, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False)
    log["sha256_run1"] = hashes[0]
    log["sha256_run2"] = hashes[1]
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    validation = run_validation(raw, clean_subs.astype(str))
    validation.to_csv("outputs/validation_report.csv", index=False)
    imputation_experiment(clean_subs).to_csv("outputs/imputation_experiment.csv", index=False)
    print(json.dumps(log, indent=2))
    print(validation.to_string(index=False))
    print(imputation_experiment(clean_subs).to_string(index=False))


if __name__ == "__main__":
    main()
