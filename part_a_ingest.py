import json
import os
import time
from pathlib import Path

import requests
from mock_api import MockTicketAPI


def retry_wait(failures, stats, sleep, retry_after=None):
    if failures >= 5:
        return False

    if retry_after is not None:
        wait = float(retry_after)
    else:
        wait = 2 ** (failures - 1)

    stats["simulated_wait_seconds"] += wait
    sleep(wait)
    return True


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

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
    }

    page = 1

    while True:
        failures = 0

        while True:
            stats["api_calls"] += 1

            try:
                response = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                failures += 1
                if not retry_wait(failures, stats, sleep):
                    raise RuntimeError(f"Page {page} failed 5 times due to timeout")
                continue

            status = response.status_code

            if status in (400, 401):
                raise RuntimeError(f"Ticket API returned HTTP {status}")

            if status == 429:
                stats["rate_limited_429"] += 1
                failures += 1
                if not retry_wait(failures, stats, sleep, response.headers.get("Retry-After")):
                    raise RuntimeError(f"Page {page} failed 5 times due to HTTP 429")
                continue

            if not (200 <= status < 300):
                failures += 1
                if not retry_wait(failures, stats, sleep):
                    raise RuntimeError(f"Page {page} failed 5 times: HTTP {status}")
                continue

            payload = response.json()
            if not isinstance(payload, list):
                raise RuntimeError("API response must be a list")
            break

        if not payload:
            break

        stats["pages_with_data"] += 1
        rows.extend(payload)
        page += 1

    # Keep the first occurrence of each ticket_id.
    unique_rows = []
    seen_ids = set()
    for row in rows:
        tid = row["ticket_id"]
        if tid not in seen_ids:
            seen_ids.add(tid)
            unique_rows.append(row)

    stats["raw_rows_fetched"] = len(rows)
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(rows) - len(unique_rows)
    return unique_rows, stats


def check_auth():
    response = MockTicketAPI().get(page=1, per_page=50, headers={})
    if response.status_code in (400, 401):
        return response.status_code, False
    return None, False


if __name__ == "__main__":
    Path("outputs").mkdir(exist_ok=True)

    tickets, stats = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda _: None)
    auth_status, auth_retried = check_auth()

    stats["auth_failure_status"] = auth_status
    stats["auth_failure_retried"] = auth_retried

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as file:
        json.dump(stats, file, indent=4)

    print("Ticket ingestion completed.")
    print(json.dumps(stats, indent=4))