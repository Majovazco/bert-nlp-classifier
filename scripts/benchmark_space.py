"""Benchmark de latencia del Space BERT TripAdvisor Rooms.

Reutiliza exactamente el cliente y la llamada de tests/test_space.py:
Client("Majovzco/bert-tripadvisor-rooms") y client.predict(texto, api_name="/predict"),
con la misma reseña positiva de ese test.
"""
import statistics
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from gradio_client import Client

SPACE_ID = "Majovzco/bert-tripadvisor-rooms"
TEXT = (
    "The room was spotless, spacious and quiet, with a very comfortable bed "
    "and a great view. I slept perfectly and would definitely stay again."
)
N = 20


def percentile(data, pct):
    """Percentil con interpolación lineal, como numpy.percentile por defecto."""
    s = sorted(data)
    if len(s) == 1:
        return s[0]
    rank = pct / 100 * (len(s) - 1)
    low = int(rank)
    high = min(low + 1, len(s) - 1)
    frac = rank - low
    return s[low] + (s[high] - s[low]) * frac


def main():
    client = Client(SPACE_ID, httpx_kwargs={"timeout": 120})
    latencies_ms = []
    for i in range(N):
        start = time.perf_counter()
        result = client.predict(TEXT, api_name="/predict")
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies_ms.append(elapsed_ms)
        print(f"call {i + 1:02d}: {elapsed_ms:.1f} ms -> {str(result)[:80]}")

    first_ms = latencies_ms[0]
    rest = latencies_ms[1:]
    p50 = percentile(rest, 50)
    p95 = percentile(rest, 95)
    now = datetime.now(ZoneInfo("America/Mexico_City"))
    date_str = now.strftime("%Y-%m-%d")
    line = (
        f"Latency (20 sequential calls, {date_str}): "
        f"p50 {p50:.0f} ms, p95 {p95:.0f} ms (first call {first_ms:.0f} ms)."
    )
    report = f"""# Latency benchmark — BERT TripAdvisor Rooms Space

- Date/time (CDMX): {now.strftime('%Y-%m-%d %H:%M %Z')}
- Space: {SPACE_ID}
- Calls: n=20 sequential, same positive review as tests/test_space.py
- First call (possible cold start): {first_ms:.1f} ms
- p50 (calls 2-20): {p50:.1f} ms
- p95 (calls 2-20): {p95:.1f} ms
- Min (calls 2-20): {min(rest):.1f} ms
- Max (calls 2-20): {max(rest):.1f} ms
- Mean (calls 2-20): {statistics.mean(rest):.1f} ms

{line}
"""
    out = Path(__file__).resolve().parent.parent / "docs" / f"latency-{date_str}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
