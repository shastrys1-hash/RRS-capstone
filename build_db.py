import os
import sqlite3
import pandas as pd

DB_PATH = "data/care.db"


def get_connection(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def build_database():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = get_connection(DB_PATH)
    try:
        with open("schema.sql", encoding="utf-8") as f:
            conn.executescript(f.read())
        conn.execute("PRAGMA foreign_keys = ON;")

        # 1. Load plans
        plans_df = pd.read_csv("data/plans.csv")
        plans_df[["plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb"]].to_sql(
            "plans", conn, if_exists="append", index=False
        )

        # 2. Load subscribers (exclude *_imputed and bookkeeping columns; autopay -> 1/0)
        subs_df = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
        subs_load = pd.DataFrame({
            "subscriber_id": subs_df["subscriber_id"],
            "name": subs_df["name"],
            "phone": subs_df["phone"],
            "city": subs_df["city"],
            "plan_id": subs_df["plan_id"],
            "contract": subs_df["contract"],
            "tenure_months": subs_df["tenure_months"].astype(int),
            "monthly_charges_inr": subs_df["monthly_charges_inr"].astype(float),
            "support_calls_30d": subs_df["support_calls_30d"].astype(int),
            "autopay": subs_df["autopay"].map({"Yes": 1, "No": 0}).astype(int),
            "signup_date": subs_df["signup_date"].replace({"": None}),
            "cancellation_reason": subs_df["cancellation_reason"].replace({"": None}),
            "retention_offer_declined": subs_df["retention_offer_declined"].astype(int),
            "churned": subs_df["churned"].astype(int),
        })
        subs_load.to_sql("subscribers", conn, if_exists="append", index=False)

        # 3. Load agents
        agents_df = pd.read_csv("data/agents.csv")
        agents_df[["agent_id", "agent_name", "city", "hours_before", "hours_after"]].to_sql(
            "agents", conn, if_exists="append", index=False
        )

        # 4. Load tickets
        tickets_df = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
        tickets_load = pd.DataFrame({
            "ticket_id": tickets_df["ticket_id"],
            "subscriber_id": tickets_df["subscriber_id"],
            "created_at": tickets_df["created_at"],
            "category": tickets_df["category"],
            "channel": tickets_df["channel"],
            "priority": tickets_df["priority"],
            "city": tickets_df["city"],
            "agent_id": tickets_df["agent_id"],
            "resolution_hours": tickets_df["resolution_hours"].apply(
                lambda x: float(x) if x != "" else None
            ),
            "text": tickets_df["text"],
        })
        tickets_load.to_sql("tickets", conn, if_exists="append", index=False)

        # 5. Load monthly_usage
        usage_df = pd.read_csv("data/clean/monthly_usage.csv")
        usage_df[["subscriber_id", "month", "data_gb"]].to_sql(
            "monthly_usage", conn, if_exists="append", index=False
        )

        conn.commit()

        # Write outputs/db_counts.csv
        tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
        counts = []
        for tbl in tables:
            n = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            counts.append({"table": tbl, "rows": n})
        pd.DataFrame(counts).to_csv("outputs/db_counts.csv", index=False)

        # Task 2: Constraint tests (each rolled back via savepoint)
        existing_phone = conn.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
        test_results = []

        def run_failing_insert(test_name, sql, params):
            conn.execute("SAVEPOINT sp_test;")
            try:
                conn.execute(sql, params)
                conn.execute("ROLLBACK TO sp_test;")
                conn.execute("RELEASE sp_test;")
                test_results.append({"test": test_name, "raised": False, "message": "No error raised"})
            except sqlite3.IntegrityError as exc:
                conn.execute("ROLLBACK TO sp_test;")
                conn.execute("RELEASE sp_test;")
                test_results.append({"test": test_name, "raised": True, "message": str(exc)})

        sub_sql = """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d,
                autopay, signup_date, cancellation_reason,
                retention_offer_declined, churned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        # 1. fk_unknown_plan
        run_failing_insert(
            "fk_unknown_plan",
            sub_sql,
            ("S9991", "Test User", "9000000001", "Delhi", "P99", "month-to-month", 12, 499.0, 0, 1, "2025-01-01", None, 0, 0),
        )

        # 2. pk_duplicate
        run_failing_insert(
            "pk_duplicate",
            sub_sql,
            ("S0001", "Test User", "9000000002", "Delhi", "P01", "month-to-month", 12, 499.0, 0, 1, "2025-01-01", None, 0, 0),
        )

        # 3. unique_phone
        run_failing_insert(
            "unique_phone",
            sub_sql,
            ("S9993", "Test User", existing_phone, "Delhi", "P01", "month-to-month", 12, 499.0, 0, 1, "2025-01-01", None, 0, 0),
        )

        # 4. not_null_name
        run_failing_insert(
            "not_null_name",
            sub_sql,
            ("S9994", None, "9000000004", "Delhi", "P01", "month-to-month", 12, 499.0, 0, 1, "2025-01-01", None, 0, 0),
        )

        # 5. fk_unknown_subscriber
        run_failing_insert(
            "fk_unknown_subscriber",
            """
            INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category, channel,
                priority, city, agent_id, resolution_hours, text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("T99999", "S9999", "2026-06-01 10:00:00", "billing", "app", "normal", "Delhi", "A01", 5.0, "Test ticket"),
        )

        # 6. defaults test (omit country and support_calls_30d)
        conn.execute("SAVEPOINT sp_defaults;")
        conn.execute(
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, autopay,
                signup_date, cancellation_reason, retention_offer_declined, churned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("S9996", "Default Test", "9000000006", "Delhi", "P01", "month-to-month", 12, 499.0, 1, "2025-01-01", None, 0, 0),
        )
        row_def = conn.execute(
            "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9996'"
        ).fetchone()
        conn.execute("ROLLBACK TO sp_defaults;")
        conn.execute("RELEASE sp_defaults;")
        test_results.append({
            "test": "defaults",
            "raised": False,
            "message": f"country={row_def[0]};support_calls_30d={row_def[1]}",
        })

        pd.DataFrame(test_results).to_csv("outputs/constraint_tests.csv", index=False)
        print("Database built successfully.")
        print("DB counts:\n", pd.DataFrame(counts).to_string(index=False))
        print("\nConstraint tests:\n", pd.DataFrame(test_results).to_string(index=False))
    finally:
        conn.close()


if __name__ == "__main__":
    build_database()