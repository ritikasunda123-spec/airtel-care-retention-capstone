"""Reconcile SQLite query results against pandas and DuckDB."""
import re
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9
# SQLite ROUND rounds exact halves away from zero while pandas rounds to even,
# so a value such as -15.625 can appear as -15.63 in SQLite and -15.62 in pandas;
# compare floats with abs(a - b) <= 0.01 + 1e-9 to absorb that half-way rounding.


def query_sql(name):
    text = open("queries.sql", encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))[name].strip().rstrip(";")


def load():
    subs = pd.read_csv("data/clean/subscribers.csv")
    plans = pd.read_csv("data/plans.csv")
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    usage = pd.read_csv("data/clean/monthly_usage.csv")
    return subs, plans, tickets, usage


def pandas_q02(subs):
    out = subs.groupby("plan_id", as_index=False).agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churn_rate_pct=("churned", lambda s: 100.0 * s.mean()),
    )
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = out["churn_rate_pct"].round(2)
    return out.sort_values("plan_id").reset_index(drop=True)


def pandas_q03(plans, subs):
    counts = subs.groupby("plan_id", as_index=False).agg(subscribers=("subscriber_id", "count"))
    out = plans[["plan_id", "plan_name"]].merge(counts, on="plan_id", how="left")
    out["subscribers"] = out["subscribers"].fillna(0).astype(int)
    return out.sort_values("plan_id").reset_index(drop=True)


def pandas_q05(tickets):
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(subs):
    df = subs.copy()
    df["city_avg_charges_inr"] = df.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    df = df.sort_values(["city", "monthly_charges_inr", "subscriber_id"],
                        ascending=[True, False, True], kind="stable")
    df["row_num"] = df.groupby("city").cumcount() + 1
    df["rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = (df.groupby("city")["monthly_charges_inr"]
                       .rank(method="dense", ascending=False).astype(int))
    out = df[df["row_num"] <= 3][["city", "subscriber_id", "monthly_charges_inr",
                                  "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]]
    return out.sort_values(["city", "row_num"]).reset_index(drop=True)


def pandas_q08(usage):
    df = usage.sort_values(["subscriber_id", "month"], kind="stable").copy()
    grouped = df.groupby("subscriber_id", sort=False)
    df["usage_sep_gb"] = grouped["data_gb"].shift(1)
    df["usage_3m_avg_gb"] = df["data_gb"].rolling(3).mean().reset_index(level=0, drop=True)
    out = df[df["month"] == "2026-10"].copy()
    out["usage_change_pct"] = ((out["data_gb"] - out["usage_sep_gb"]) * 100.0 / out["usage_sep_gb"]).round(2)
    out["usage_3m_avg_gb"] = out["usage_3m_avg_gb"].round(2)
    out = out[["subscriber_id", "data_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]
    out = out.rename(columns={"data_gb": "usage_oct_gb"})
    return out.sort_values("subscriber_id").reset_index(drop=True)


def duckdb_q07(subs):
    sql = """
    WITH ranked AS (
        SELECT city, subscriber_id, monthly_charges_inr,
               ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) AS row_num,
               RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
               DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
               ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
        FROM subs
    )
    SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
    FROM ranked WHERE row_num <= 3 ORDER BY city, row_num
    """
    return duckdb.sql(sql).df()


def compare(sql_df, other_df):
    if len(sql_df) != len(other_df) or list(sql_df.columns) != list(other_df.columns):
        return False
    a = sql_df.reset_index(drop=True)
    b = other_df.reset_index(drop=True)[list(a.columns)]
    for col in a.columns:
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            both_na = x.isna() & y.isna()
            diff_ok = np.isclose(x.astype(float), y.astype(float), atol=TOL, rtol=0)
            if not (both_na | diff_ok).all():
                return False
        elif not x.astype(str).equals(y.astype(str)):
            return False
    return True


def time_call(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def main():
    subs, plans, tickets, usage = load()
    sql_con = sqlite3.connect("data/care.db")
    sql_con.execute("PRAGMA foreign_keys = ON")
    sql_frames = {name: pd.read_csv("outputs/sql_%s.csv" % name)
                  for name in ("q02_plan_summary", "q03_plan_leftjoin", "q05_set_operations",
                               "q07_top_per_city", "q08_usage_trend")}
    pandas_builders = {
        "q02": lambda: pandas_q02(subs),
        "q03": lambda: pandas_q03(plans, subs),
        "q05": lambda: pandas_q05(tickets),
        "q07": lambda: pandas_q07(subs),
        "q08": lambda: pandas_q08(usage),
    }
    results = []
    timings = []
    for key, name in (("q02", "q02_plan_summary"), ("q03", "q03_plan_leftjoin"),
                      ("q05", "q05_set_operations"), ("q07", "q07_top_per_city"),
                      ("q08", "q08_usage_trend")):
        other, _ = time_call(pandas_builders[key])
        match = compare(sql_frames[name], other)
        results.append({"query": key, "engine": "pandas",
                        "rows_sql": len(sql_frames[name]), "rows_other": len(other),
                        "match": match})
    duck, _ = time_call(lambda: duckdb_q07(subs))
    results.append({"query": "q07", "engine": "duckdb",
                    "rows_sql": len(sql_frames["q07_top_per_city"]),
                    "rows_other": len(duck),
                    "match": compare(sql_frames["q07_top_per_city"], duck)})
    pd.DataFrame(results, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_csv(
        "outputs/sql_pandas_reconciliation.csv", index=False)

    duckdb.register("usage_tbl", usage)
    for key, name in (("q07", "q07_top_per_city"), ("q08", "q08_usage_trend")):
        _, elapsed = time_call(lambda n=name: pd.read_sql_query(query_sql(n), sql_con))
        timings.append({"engine": "sqlite", "query": key, "seconds": round(elapsed, 6)})
        _, elapsed = time_call(lambda k=key: pandas_builders[k]())
        timings.append({"engine": "pandas", "query": key, "seconds": round(elapsed, 6)})
        if key == "q07":
            _, elapsed = time_call(lambda: duckdb_q07(subs))
        else:
            _, elapsed = time_call(lambda: duckdb.sql(
                "SELECT subscriber_id, data_gb AS usage_oct_gb, "
                "LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS usage_sep_gb, "
                "ROUND((data_gb - LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month)) * 100.0 "
                "/ LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month), 2) AS usage_change_pct, "
                "ROUND(AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month "
                "ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS usage_3m_avg_gb "
                "FROM usage_tbl WHERE month = '2026-10' ORDER BY subscriber_id").df())
        timings.append({"engine": "duckdb", "query": key, "seconds": round(elapsed, 6)})
    pd.DataFrame(timings, columns=["engine", "query", "seconds"]).to_csv(
        "outputs/engine_comparison.csv", index=False)

    q01_unpaged = query_sql("q01_filter").replace("LIMIT 10 OFFSET 5", "").replace("LIMIT 10 OFFSET 5;", "")
    count = len(pd.read_sql_query(q01_unpaged, sql_con))
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write("%d\n" % count)
    sql_con.close()
    print(pd.DataFrame(results).to_string(index=False))
    print("q01 unpaged rows:", count)


if __name__ == "__main__":
    main()
