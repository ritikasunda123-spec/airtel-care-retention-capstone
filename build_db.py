"""Build the constrained SQLite database from Part A's clean files and test constraints."""
import os
import sqlite3

import pandas as pd

DB = "data/care.db"


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load(con):
    con.executescript(open("schema.sql", encoding="utf-8").read())
    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    subs = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    agents = pd.read_csv("data/agents.csv", dtype=str, keep_default_na=False)
    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    usage = pd.read_csv("data/clean/monthly_usage.csv", dtype=str, keep_default_na=False)

    con.executemany(
        "INSERT INTO plans VALUES (?,?,?,?,?)",
        [tuple(r) for r in plans.itertuples(index=False, name=None)],
    )
    sub_rows = []
    for row in subs.itertuples(index=False):
        sub_rows.append((
            row.subscriber_id, row.name, row.phone, row.city, row.plan_id,
            row.contract, int(row.tenure_months), float(row.monthly_charges_inr),
            int(row.support_calls_30d), 1 if row.autopay == "Yes" else 0,
            row.signup_date or None, row.cancellation_reason or None,
            int(row.retention_offer_declined), int(row.churned),
        ))
    con.executemany(
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, "
        "tenure_months, monthly_charges_inr, support_calls_30d, autopay, signup_date, "
        "cancellation_reason, retention_offer_declined, churned) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        sub_rows,
    )
    con.executemany(
        "INSERT INTO agents VALUES (?,?,?,?,?)",
        [tuple(r) for r in agents.itertuples(index=False, name=None)],
    )
    ticket_rows = []
    for row in tickets.itertuples(index=False):
        ticket_rows.append((
            row.ticket_id, row.subscriber_id, row.created_at, row.category,
            row.channel, row.priority, row.city, row.agent_id,
            float(row.resolution_hours) if row.resolution_hours != "" else None,
            row.text,
        ))
    con.executemany(
        "INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?,?,?)", ticket_rows,
    )
    con.executemany(
        "INSERT INTO monthly_usage VALUES (?,?,?)",
        [tuple(r) for r in usage.itertuples(index=False, name=None)],
    )
    con.commit()


def constraint_tests(con):
    first_sub = con.execute("SELECT * FROM subscribers WHERE subscriber_id='S0001'").fetchone()
    first_phone = first_sub[2]
    first_ticket = con.execute("SELECT * FROM tickets LIMIT 1").fetchone()
    sub_sql = (
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, "
        "tenure_months, monthly_charges_inr, support_calls_30d, autopay, signup_date, "
        "cancellation_reason, retention_offer_declined, churned) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
    )
    ticket_sql = "INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?,?,?)"
    cases = [
        ("fk_unknown_plan", sub_sql,
         ("S9001", "Test User", "9000000001", "Delhi", "P99", "month-to-month",
          12, 500.0, 1, 1, "2026-01-01", None, 0, 0)),
        ("pk_duplicate", sub_sql,
         ("S0001", "Dup Key", "9000000002", "Delhi", "P01", "month-to-month",
          12, 500.0, 1, 1, "2026-01-01", None, 0, 0)),
        ("unique_phone", sub_sql,
         ("S9002", "Dup Phone", first_phone, "Delhi", "P01", "month-to-month",
          12, 500.0, 1, 1, "2026-01-01", None, 0, 0)),
        ("not_null_name", sub_sql,
         ("S9003", None, "9000000003", "Delhi", "P01", "month-to-month",
          12, 500.0, 1, 1, "2026-01-01", None, 0, 0)),
        ("fk_unknown_subscriber", ticket_sql,
         ("T9999", "S9999", first_ticket[2], first_ticket[3], first_ticket[4],
          first_ticket[5], first_ticket[6], first_ticket[7], first_ticket[8],
          first_ticket[9])),
    ]
    results = []
    for name, sql, params in cases:
        try:
            con.execute(sql, params)
            results.append({"test": name, "raised": False, "message": ""})
        except sqlite3.IntegrityError as exc:
            results.append({"test": name, "raised": True, "message": str(exc)})
    con.execute(
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, "
        "tenure_months, monthly_charges_inr, autopay, signup_date, "
        "cancellation_reason, retention_offer_declined, churned) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("S9004", "Default User", "9000000004", "Delhi", "P01", "month-to-month",
         12, 500.0, 1, "2026-01-01", None, 0, 0),
    )
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id='S9004'"
    ).fetchone()
    results.append({"test": "defaults", "raised": False,
                    "message": "country=%s;support_calls_30d=%d" % (country, calls)})
    con.rollback()
    return pd.DataFrame(results, columns=["test", "raised", "message"])


def main():
    if os.path.exists(DB):
        os.remove(DB)
    con = connect()
    load(con)
    counts = [(t, con.execute("SELECT COUNT(*) FROM " + t).fetchone()[0])
              for t in ("plans", "subscribers", "agents", "tickets", "monthly_usage")]
    pd.DataFrame(counts, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)
    constraint_tests(con).to_csv("outputs/constraint_tests.csv", index=False)
    con.close()
    print(pd.DataFrame(counts, columns=["table", "rows"]).to_string(index=False))


if __name__ == "__main__":
    main()
