"""Fetch tickets from the paginated, rate-limited stand-in service."""
import json
import os
import time


import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep, headers=None):
    if headers is None:
        token = os.environ.get("CARE_API_TOKEN", "demo-key")
        headers = {"Authorization": "Bearer " + token}
    rows = []
    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
        "auth_failure_status": None,
        "auth_failure_retried": False,
    }
    page = 1
    while True:
        consecutive_failures = 0
        while True:
            stats["api_calls"] += 1
            try:
                response = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                consecutive_failures += 1
                stats["timeouts"] += 1
                if consecutive_failures > 5:
                    raise RuntimeError("page %d failed after 5 consecutive timeouts" % page)
                wait = 2 ** (consecutive_failures - 1)
                stats["simulated_wait_seconds"] += wait
                sleep(wait)
                continue
            if response.status_code in (400, 401):
                raise RuntimeError("auth/request failure with status %s" % response.status_code)
            if response.status_code == 429:
                consecutive_failures += 1
                stats["rate_limited_429"] += 1
                if consecutive_failures > 5:
                    raise RuntimeError("page %d failed after 5 consecutive 429s" % page)
                retry_after = response.headers.get("Retry-After")
                wait = float(retry_after) if retry_after is not None else 2 ** (consecutive_failures - 1)
                stats["simulated_wait_seconds"] += wait
                sleep(wait)
                continue
            if not response.ok:
                raise RuntimeError("unexpected status %s" % response.status_code)
            break
        batch = response.json()
        if not batch:
            break
        stats["pages_with_data"] += 1
        rows.extend(batch)
        page += 1
    seen = set()
    unique = []
    for row in rows:
        tid = row["ticket_id"]
        if tid not in seen:
            seen.add(tid)
            unique.append(row)
    stats["raw_rows_fetched"] = len(rows)
    stats["unique_tickets"] = len(unique)
    stats["duplicates_removed"] = len(rows) - len(unique)
    return unique, stats


def probe_auth_failure(sleep):
    api = MockTicketAPI()
    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
        "auth_failure_status": None,
        "auth_failure_retried": False,
    }
    try:
        fetch_all(api, per_page=50, sleep=sleep, headers={})
    except RuntimeError as exc:
        status = int(str(exc).split("status ")[-1])
        stats["auth_failure_status"] = status
        stats["auth_failure_retried"] = api.calls > 1
    return stats


def main():
    os.makedirs("outputs", exist_ok=True)
    no_sleep = lambda s: None
    rows, stats = fetch_all(MockTicketAPI(), per_page=50, sleep=no_sleep)
    auth = probe_auth_failure(no_sleep)
    stats["auth_failure_status"] = auth["auth_failure_status"]
    stats["auth_failure_retried"] = auth["auth_failure_retried"]
    if float(stats["simulated_wait_seconds"]).is_integer():
        stats["simulated_wait_seconds"] = int(stats["simulated_wait_seconds"])
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
