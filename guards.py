from collections import deque
import os
import re
import pandas as pd

BLOCKED_PHRASES = [
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
]
REPEATED_RE = re.compile(r"(.)\1{7,}")


def guard(text: str) -> str:
    if text is None or text.strip() == "":
        return "empty"
    if len(text) > 300:
        return "too_long"
    lowered = text.lower()
    for phrase in BLOCKED_PHRASES:
        if phrase in lowered:
            return "blocked_keyword"
    if REPEATED_RE.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls: int = 10, window_seconds: int = 60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_timestamps = deque()

    def allow(self, timestamp: float) -> bool:
        cutoff = timestamp - self.window_seconds
        while self.allowed_timestamps and self.allowed_timestamps[0] <= cutoff:
            self.allowed_timestamps.popleft()
        if len(self.allowed_timestamps) < self.max_calls:
            self.allowed_timestamps.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    guard_df = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    g_rows = []
    for _, row in guard_df.iterrows():
        got = guard(row["text"])
        expected = row["expected"]
        g_rows.append({
            "test_id": row["test_id"],
            "expected": expected,
            "got": got,
            "pass": bool(got == expected),
        })
    g_out = pd.DataFrame(g_rows)
    g_out.to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rl_rows = []
    for idx, ts in enumerate(timestamps):
        rl_rows.append({
            "index": idx,
            "timestamp": ts,
            "allowed": bool(limiter.allow(ts)),
        })
    rl_out = pd.DataFrame(rl_rows)
    rl_out.to_csv("outputs/rate_limit_results.csv", index=False)

    print("E3 Guards complete.")
    print("\nGuard Results:\n", g_out.to_string(index=False))
    print("\nRate Limit Results:\n", rl_out.to_string(index=False))


if __name__ == "__main__":
    main()