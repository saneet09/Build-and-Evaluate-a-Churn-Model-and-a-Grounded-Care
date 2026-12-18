from collections import deque
import csv
import os
import pandas as pd

BLOCKED_PHRASES = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)


def _has_repeated_run(text: str, run_len: int = 8) -> bool:
    if not text or len(text) < run_len:
        return False
    count = 1
    for i in range(1, len(text)):
        if text[i] == text[i - 1]:
            count += 1
            if count >= run_len:
                return True
        else:
            count = 1
    return False


def guard(text: str) -> str:
    raw = "" if text is None else str(text)
    if raw.strip() == "":
        return "empty"
    if len(raw) > 300:
        return "too_long"
    if any(phrase in raw.lower() for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"
    if _has_repeated_run(raw, run_len=8):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls: int = 10, window_seconds: float = 60.0) -> None:
        self.max_calls = int(max_calls)
        self.window_seconds = float(window_seconds)
        self._allowed_timestamps: deque[float] = deque()

    def allow(self, timestamp: float) -> bool:
        t = float(timestamp)
        lower_bound = t - self.window_seconds
        while self._allowed_timestamps and self._allowed_timestamps[0] <= lower_bound:
            self._allowed_timestamps.popleft()

        if len(self._allowed_timestamps) < self.max_calls:
            self._allowed_timestamps.append(t)
            return True
        return False


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    guards_df = pd.read_csv("data/guard_tests.csv", keep_default_na=False)

    guard_rows = []
    for _, row in guards_df.iterrows():
        got = guard(row["text"])
        exp = str(row["expected"])
        guard_rows.append(
            {
                "test_id": str(row["test_id"]),
                "expected": exp,
                "got": got,
                "pass": bool(got == exp),
            }
        )

    with open("outputs/guard_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["test_id", "expected", "got", "pass"])
        writer.writeheader()
        writer.writerows(guard_rows)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rl_rows = []
    for idx, ts in enumerate(timestamps):
        rl_rows.append(
            {
                "index": idx,
                "timestamp": ts,
                "allowed": bool(limiter.allow(ts)),
            }
        )

    with open("outputs/rate_limit_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "timestamp", "allowed"])
        writer.writeheader()
        writer.writerows(rl_rows)


if __name__ == "__main__":
    main()