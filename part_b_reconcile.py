# Rounding difference note:
# SQLite's ROUND(x, 2) uses round-half-away-from-zero, whereas pandas/NumPy uses round-half-to-even (banker's rounding).
# On exact half-cent values (such as S1861: SQLite -15.63 vs pandas -15.62), the engines can differ by 0.01,
# and floating-point arithmetic makes abs(-15.63 - -15.62) = 0.010000000000001563, so comparisons use tol = 0.01 + 1e-9.

import os
import re
import sqlite3
import time
import duckdb
import numpy as np
import pandas as pd

DB_PATH = "data/care.db"
TOL = 0.01 + 1e-9


def parse_queries(sql_path="queries.sql"):
    with open(sql_path, encoding="utf-8") as f:
        text = f.read()
    parts = re.split(r"^--\s*name:\s*(\S+)\s*$", text, flags=re.MULTILINE)
    queries = {}
    for i in range(1, len(parts), 2):
        queries[parts[i].strip()] = parts[i + 1].strip()
    return queries


def dataframes_match(df_sql, df_other, tol=TOL):
    if len(df_sql) != len(df_other) or list(df_sql.columns) != list(df_other.columns):
        return False
    a = df_sql.reset_index(drop=True)
    b = df_other.reset_index(drop=True)
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) or pd.api.types.is_numeric_dtype(b[col]):
            va = pd.to_numeric(a[col], errors="coerce").to_numpy(dtype=float)
            vb = pd.to_numeric(b[col], errors="coerce").to_numpy(dtype=float)
            both_nan = np.isnan(va) & np.isnan(vb)
            close = np.isclose(va, vb, atol=tol, rtol=0)
            if not np.all(both_nan | close):
                return False
        else:
            sa = a[col].fillna("").astype(str).tolist()
            sb = b[col].fillna("").astype(str).tolist()
            if sa != sb:
                return False
    return True


def main():
    os.makedirs("outputs", exist_ok=True)
    queries = parse_queries("queries.sql")

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")

    plans_df = pd.read_sql_query("SELECT * FROM plans", conn)
    subs_df = pd.read_sql_query("SELECT * FROM subscribers", conn)
    tickets_df = pd.read_sql_query("SELECT * FROM tickets", conn)
    usage_df = pd.read_sql_query("SELECT * FROM monthly_usage", conn)

    # Save q09_features to outputs/subscriber_features.csv
    q09_df = pd.read_sql_query(queries["q09_features"], conn)
    q09_df.to_csv("outputs/subscriber_features.csv", index=False)

    # Unpaged q01 row count
    unpaged_q01 = subs_df[
        subs_df["city"].isin(["Delhi", "Pune"])
        & subs_df["monthly_charges_inr"].between(600, 900)
        & subs_df["name"].str.startswith("A")
    ]
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(f"{len(unpaged_q01)}\n")

    reconcile_rows = []
    timing_rows = []

    # --- q02_plan_summary (SQLite vs pandas) ---
    sql_q02 = pd.read_sql_query(queries["q02_plan_summary"], conn)
    merged_q02 = pd.merge(plans_df[["plan_id"]], subs_df, on="plan_id", how="inner")
    pd_q02 = (
        merged_q02.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_sum=("churned", "sum"),
        )
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    pd_q02["avg_charges_inr"] = pd_q02["avg_charges_inr"].round(2)
    pd_q02["churn_rate_pct"] = (100.0 * pd_q02["churn_sum"] / pd_q02["subscribers"]).round(2)
    pd_q02 = pd_q02[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]
    reconcile_rows.append({
        "query": "q02_plan_summary",
        "engine": "pandas",
        "rows_sql": len(sql_q02),
        "rows_other": len(pd_q02),
        "match": dataframes_match(sql_q02, pd_q02),
    })

    # --- q03_plan_leftjoin (SQLite vs pandas) ---
    sql_q03 = pd.read_sql_query(queries["q03_plan_leftjoin"], conn)
    merged_q03 = pd.merge(plans_df[["plan_id", "plan_name"]], subs_df[["subscriber_id", "plan_id"]], on="plan_id", how="left")
    pd_q03 = (
        merged_q03.groupby(["plan_id", "plan_name"], as_index=False)
        .agg(subscribers=("subscriber_id", "count"))
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    reconcile_rows.append({
        "query": "q03_plan_leftjoin",
        "engine": "pandas",
        "rows_sql": len(sql_q03),
        "rows_other": len(pd_q03),
        "match": dataframes_match(sql_q03, pd_q03),
    })

    # --- q05_set_operations (SQLite vs Python sets) ---
    sql_q05 = pd.read_sql_query(queries["q05_set_operations"], conn)
    billing_subs = set(tickets_df.loc[tickets_df["category"] == "billing", "subscriber_id"])
    router_subs = set(tickets_df.loc[tickets_df["text"].str.lower().str.contains("router", na=False), "subscriber_id"])
    pd_q05 = pd.DataFrame([{
        "n_union_all": len(billing_subs) + len(router_subs),
        "n_union": len(billing_subs | router_subs),
        "n_intersect": len(billing_subs & router_subs),
        "n_billing_only": len(billing_subs - router_subs),
    }])
    reconcile_rows.append({
        "query": "q05_set_operations",
        "engine": "pandas",
        "rows_sql": len(sql_q05),
        "rows_other": len(pd_q05),
        "match": dataframes_match(sql_q05, pd_q05),
    })

    # --- q07_top_per_city (SQLite vs pandas vs DuckDB) ---
    t0 = time.perf_counter()
    sql_q07 = pd.read_sql_query(queries["q07_top_per_city"], conn)
    timing_rows.append({"engine": "sqlite", "query": "q07_top_per_city", "seconds": round(time.perf_counter() - t0, 6)})

    t0 = time.perf_counter()
    s7 = subs_df.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).copy()
    s7["row_num"] = s7.groupby("city").cumcount() + 1
    s7["rnk"] = s7.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    s7["dense_rnk"] = s7.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    s7["city_avg_charges_inr"] = s7.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    pd_q07 = (
        s7[s7["row_num"] <= 3][
            ["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]
        ]
        .sort_values(["city", "row_num"])
        .reset_index(drop=True)
    )
    timing_rows.append({"engine": "pandas", "query": "q07_top_per_city", "seconds": round(time.perf_counter() - t0, 6)})

    t0 = time.perf_counter()
    duck_q07 = duckdb.sql("""
        WITH ranked AS (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,
                ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
                RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
            FROM subs_df
        )
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            row_num,
            rnk,
            dense_rnk,
            city_avg_charges_inr
        FROM ranked
        WHERE row_num <= 3
        ORDER BY city ASC, row_num ASC
    """).df()
    timing_rows.append({"engine": "duckdb", "query": "q07_top_per_city", "seconds": round(time.perf_counter() - t0, 6)})

    reconcile_rows.append({
        "query": "q07_top_per_city",
        "engine": "pandas",
        "rows_sql": len(sql_q07),
        "rows_other": len(pd_q07),
        "match": dataframes_match(sql_q07, pd_q07),
    })
    reconcile_rows.append({
        "query": "q07_top_per_city",
        "engine": "duckdb",
        "rows_sql": len(sql_q07),
        "rows_other": len(duck_q07),
        "match": dataframes_match(sql_q07, duck_q07),
    })

    # --- q08_usage_trend (SQLite vs pandas vs DuckDB) ---
    t0 = time.perf_counter()
    sql_q08 = pd.read_sql_query(queries["q08_usage_trend"], conn)
    timing_rows.append({"engine": "sqlite", "query": "q08_usage_trend", "seconds": round(time.perf_counter() - t0, 6)})

    t0 = time.perf_counter()
    u8 = usage_df.sort_values(["subscriber_id", "month"]).copy()
    u8["usage_sep_gb"] = u8.groupby("subscriber_id")["data_gb"].shift(1)
    u8["usage_3m_avg_gb"] = (
        u8.groupby("subscriber_id")["data_gb"]
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .round(2)
    )
    u8_oct = u8[u8["month"] == "2026-10"].copy()
    u8_oct["usage_oct_gb"] = u8_oct["data_gb"]
    u8_oct["usage_change_pct"] = (
        100.0 * (u8_oct["usage_oct_gb"] - u8_oct["usage_sep_gb"]) / u8_oct["usage_sep_gb"]
    ).round(2)
    pd_q08 = (
        u8_oct[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]
        .sort_values("subscriber_id")
        .reset_index(drop=True)
    )
    timing_rows.append({"engine": "pandas", "query": "q08_usage_trend", "seconds": round(time.perf_counter() - t0, 6)})

    t0 = time.perf_counter()
    _ = duckdb.sql("""
        WITH usage_windowed AS (
            SELECT
                subscriber_id,
                month,
                data_gb AS usage_oct_gb,
                LAG(data_gb, 1) OVER (PARTITION BY subscriber_id ORDER BY month ASC) AS usage_sep_gb,
                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month ASC
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS raw_3m_avg
            FROM usage_df
        )
        SELECT
            subscriber_id,
            usage_oct_gb,
            usage_sep_gb,
            ROUND(100.0 * (usage_oct_gb - usage_sep_gb) / usage_sep_gb, 2) AS usage_change_pct,
            ROUND(raw_3m_avg, 2) AS usage_3m_avg_gb
        FROM usage_windowed
        WHERE month = '2026-10'
        ORDER BY subscriber_id ASC
    """).df()
    timing_rows.append({"engine": "duckdb", "query": "q08_usage_trend", "seconds": round(time.perf_counter() - t0, 6)})

    reconcile_rows.append({
        "query": "q08_usage_trend",
        "engine": "pandas",
        "rows_sql": len(sql_q08),
        "rows_other": len(pd_q08),
        "match": dataframes_match(sql_q08, pd_q08),
    })

    conn.close()

    rec_df = pd.DataFrame(reconcile_rows)
    rec_df.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

    timings_df = pd.DataFrame(timing_rows)
    timings_df.to_csv("outputs/engine_comparison.csv", index=False)

    print("Reconciliation:\n", rec_df.to_string(index=False))
    print("\nEngine timings:\n", timings_df.to_string(index=False))


if __name__ == "__main__":
    main()