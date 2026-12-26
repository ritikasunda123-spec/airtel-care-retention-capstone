"""Descriptive statistics, sampling, hypothesis tests, intervals and error rates."""
import json

import numpy as np
import pandas as pd
from scipy import stats

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
ALPHA = 0.05


def closed_tickets():
    df = pd.read_csv("data/clean/tickets.csv", dtype={"resolution_hours": str}, keep_default_na=False)
    df = df[df["resolution_hours"] != ""].copy()
    df["resolution_hours"] = df["resolution_hours"].astype(float)
    return df


def descriptives(values):
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    rows = [
        ("n", len(values)),
        ("mean", values.mean()),
        ("median", values.median()),
        ("std_sample", values.std(ddof=1)),
        ("std_population", values.std(ddof=0)),
        ("skew", values.skew()),
        ("q1", q1),
        ("q3", q3),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def outliers(values, q1, q3, std_pop):
    iqr = q3 - q1
    rows = []
    for k in (1.0, 1.5, 3.0):
        rows.append({"method": "IQR", "parameter": k,
                     "count": int((values > q3 + k * iqr).sum())})
    z = (values - values.mean()) / std_pop
    rows.append({"method": "z-score", "parameter": 3, "count": int((z.abs() > 3).sum())})
    return pd.DataFrame(rows, columns=["method", "parameter", "count"])


def city_tvd(sample, pop):
    return 0.5 * float((sample["city"].value_counts(normalize=True)
                        .sub(pop["city"].value_counts(normalize=True), fill_value=0).abs().sum()))


def sampling(df, mean_pop):
    srs = df.sample(400, random_state=7)
    stratified = df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7)
    convenience = df.sort_values(["city", "ticket_id"]).head(400)
    rows = []
    for method, sample in (("srs", srs), ("stratified", stratified), ("convenience", convenience)):
        rows.append({"method": method, "n": len(sample),
                     "mean_error": abs(sample["resolution_hours"].mean() - mean_pop),
                     "city_tvd": city_tvd(sample, df)})
    return pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"])


def clt(values):
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    pop_skew = float(pd.Series(values).skew())
    pop_std = float(np.std(values, ddof=0))
    theoretical_se = pop_std / np.sqrt(50)
    empirical_sd = float(np.std(means, ddof=1))
    return {
        "empirical_sd_of_means": empirical_sd,
        "theoretical_se": theoretical_se,
        "ratio": empirical_sd / theoretical_se,
        "skew_of_means": float(pd.Series(means).skew()),
        "skew_of_population": pop_skew,
    }


def hypothesis_tests(df, agents):
    values = df["resolution_hours"].to_numpy()
    n, mean, sd = len(values), values.mean(), values.std(ddof=1)
    t1 = (mean - 24.0) / (sd / np.sqrt(n))
    df1 = n - 1
    p1 = 2 * stats.t.sf(abs(t1), df1)

    created = pd.to_datetime(df["created_at"])
    weekday = df[created.dt.day_of_week < 5]["resolution_hours"].to_numpy()
    weekend = df[created.dt.day_of_week >= 5]["resolution_hours"].to_numpy()
    n1, n2 = len(weekday), len(weekend)
    s1, s2 = weekday.std(ddof=1), weekend.std(ddof=1)
    t2 = (weekday.mean() - weekend.mean()) / np.sqrt(s1 ** 2 / n1 + s2 ** 2 / n2)
    df2 = n1 + n2 - 2
    p2 = 2 * stats.t.sf(abs(t2), df2)

    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t3 = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
    df3 = len(diff) - 1
    p3 = 2 * stats.t.sf(abs(t3), df3)

    groups = [df[df["city"] == city]["resolution_hours"].to_numpy() for city in METROS]
    f4, p4 = stats.f_oneway(*groups)

    table = pd.crosstab(df[df["city"].isin(METROS)]["city"],
                        df[df["city"].isin(METROS)]["channel"])
    chi2, p5, dof5, _ = stats.chi2_contingency(table)

    tests = [
        ("T1", "One-sample: mean resolution hours equals 24", t1, df1, p1),
        ("T2", "Two-sample: weekday and weekend mean resolution hours equal", t2, df2, p2),
        ("T3", "Paired: agent hours_before minus hours_after has mean 0", t3, df3, p3),
        ("T4", "One-way ANOVA: mean resolution hours equal across four metro cities", f4, 3, p4),
        ("T5", "Chi-square: channel mix independent of city in four metro cities", chi2, dof5, p5),
    ]
    return pd.DataFrame([{
        "test_id": tid, "description": desc, "statistic": stat,
        "df": dof, "p_value": pval,
        "decision": "reject_H0" if pval < ALPHA else "fail_to_reject_H0",
    } for tid, desc, stat, dof, pval in tests])


def confidence_intervals(df):
    rows = []
    for city in METROS:
        values = df[df["city"] == city]["resolution_hours"].to_numpy()
        n, mean = len(values), values.mean()
        margin = stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n)
        rows.append({"city": city, "n": n, "mean": mean,
                     "ci_low": mean - margin, "ci_high": mean + margin})
    return pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"])


def error_rates(values):
    rows = []
    for true_mean, sample_size in ((24, 40), (28, 40), (24, 160), (28, 160)):
        rng = np.random.default_rng(11)
        population = values - values.mean() + true_mean
        critical = stats.t.ppf(0.975, sample_size - 1)
        rejections = 0
        for _ in range(2000):
            sample = rng.choice(population, size=sample_size, replace=True)
            t = (sample.mean() - 24.0) / (sample.std(ddof=1) / np.sqrt(sample_size))
            if abs(t) > critical:
                rejections += 1
        rows.append({"true_mean": true_mean, "sample_size": sample_size,
                     "rejection_rate": rejections / 2000})
    return pd.DataFrame(rows, columns=["true_mean", "sample_size", "rejection_rate"])


def main():
    df = closed_tickets()
    agents = pd.read_csv("data/agents.csv")
    values = df["resolution_hours"]
    desc = descriptives(values)
    desc.to_csv("outputs/descriptives.csv", index=False)
    outliers(values, desc.set_index("metric").loc["q1", "value"],
             desc.set_index("metric").loc["q3", "value"],
             desc.set_index("metric").loc["std_population", "value"]).to_csv(
                 "outputs/outliers.csv", index=False)
    mean_pop = desc.set_index("metric").loc["mean", "value"]
    sampling(df, mean_pop).to_csv("outputs/sampling.csv", index=False)
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt(values.to_numpy()), f, indent=2)
    hypothesis_tests(df, agents).to_csv("outputs/hypothesis_tests.csv", index=False)
    confidence_intervals(df).to_csv("outputs/confidence_intervals.csv", index=False)
    error_rates(values.to_numpy()).to_csv("outputs/error_rates.csv", index=False)
    print("closed tickets:", len(df), "mean:", round(mean_pop, 2))


if __name__ == "__main__":
    main()
