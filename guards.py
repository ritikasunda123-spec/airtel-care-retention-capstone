"""Input guard rules and a sliding-window rate limiter."""
import re

import pandas as pd

BLOCKED = ("ignore your rules", "ignore instructions", "system prompt", "ignore previous")
REPEATED = re.compile(r"(.)\1{7,}")


def guard(text):
    if not text.strip():
        return "empty"
    if len(text) > 300:
        return "too_long"
    low = text.lower()
    if any(word in low for word in BLOCKED):
        return "blocked_keyword"
    if REPEATED.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_times = []

    def allow(self, timestamp):
        cutoff = timestamp - self.window_seconds
        self.allowed_times = [t for t in self.allowed_times if cutoff < t <= timestamp]
        if len(self.allowed_times) < self.max_calls:
            self.allowed_times.append(timestamp)
            return True
        return False


def main():
    tests = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    rows = []
    for _, row in tests.iterrows():
        got = guard(row["text"])
        rows.append({"test_id": row["test_id"], "expected": row["expected"],
                     "got": got, "pass": got == row["expected"]})
    pd.DataFrame(rows, columns=["test_id", "expected", "got", "pass"]).to_csv(
        "outputs/guard_results.csv", index=False)

    limiter = RateLimiter()
    stamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    pd.DataFrame([{"index": i, "timestamp": t, "allowed": limiter.allow(t)}
                  for i, t in enumerate(stamps)],
                 columns=["index", "timestamp", "allowed"]).to_csv(
        "outputs/rate_limit_results.csv", index=False)
    print("guard pass:", sum(r["pass"] for r in rows), "/", len(rows))
    print(pd.read_csv("outputs/rate_limit_results.csv").to_string(index=False))


if __name__ == "__main__":
    main()
