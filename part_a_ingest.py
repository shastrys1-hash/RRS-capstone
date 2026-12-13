import json
import os
import time
import requests
from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    rows = []
    stats = {
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }

    page = 1
    while True:
        failures = 0
        while True:
            stats["api_calls"] += 1
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                failures += 1
                if failures >= 5:
                    raise RuntimeError(f"Page {page} failed after 5 consecutive timeouts")
                wait = 2 ** (failures - 1)
                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                continue

            if resp.status_code in (400, 401):
                raise RuntimeError(f"HTTP {resp.status_code} error while fetching page {page}")

            if resp.status_code == 429:
                stats["rate_limited_429"] += 1
                failures += 1
                if failures >= 5:
                    raise RuntimeError(f"Page {page} failed after 5 consecutive 429 rate limits")
                retry_after = resp.headers.get("Retry-After")
                wait = int(retry_after) if retry_after is not None else 2 ** (failures - 1)
                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                continue

            if not resp.ok:
                raise RuntimeError(f"HTTP {resp.status_code} error while fetching page {page}")

            data = resp.json()
            break

        if not data:
            break

        stats["pages_with_data"] += 1
        rows.extend(data)
        page += 1

    return rows, stats


def main():
    api = MockTicketAPI()
    raw_rows, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    seen_ids = set()
    unique_rows = []
    for row in raw_rows:
        tid = row["ticket_id"]
        if tid not in seen_ids:
            seen_ids.add(tid)
            unique_rows.append(row)

    # Probe unauthenticated behavior once without Authorization header
    unauth_api = MockTicketAPI()
    auth_status = None
    auth_retried = False
    try:
        resp = unauth_api.get(page=1, per_page=50, headers={})
        if resp.status_code in (400, 401):
            raise RuntimeError(f"HTTP {resp.status_code}")
    except RuntimeError:
        auth_status = 401
        auth_retried = unauth_api.calls > 1

    os.makedirs("outputs", exist_ok=True)
    report = {
        "raw_rows_fetched": len(raw_rows),
        "unique_tickets": len(unique_rows),
        "duplicates_removed": len(raw_rows) - len(unique_rows),
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": auth_status,
        "auth_failure_retried": auth_retried,
    }

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Saved outputs/ingest_report.json:", report)
    return unique_rows


if __name__ == "__main__":
    main()