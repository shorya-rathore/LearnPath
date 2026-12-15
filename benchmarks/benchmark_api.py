"""Benchmark LearnPath answer updates as the saved student count grows.

Run from the repository root with:
    python benchmarks/benchmark_api.py

The benchmark calls the same FastAPI route handler used by HTTP requests. It
includes BKT, recommendations, locking, and the atomic JSON snapshot write, but
excludes network and browser time. Results are saved under reports/benchmark/.
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from learnpath.api import AttemptRequest, create_app
from learnpath.store import StudentStateStore

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "reports" / "benchmark"


def _route(app: Any, path: str, method: str) -> Any:
    for route in app.routes:
        if getattr(route, "path", None) == path and method in getattr(
            route, "methods", set()
        ):
            return route.endpoint
    raise RuntimeError(f"Could not find {method} {path} route")


def _seed_snapshot(path: Path, student_count: int) -> None:
    """Create realistic, minimal existing learner records before timing."""
    students = {
        f"benchmark-{index}": {
            "attempt_count": 1,
            "mastery": {"vectors": 0.35},
            "skill_attempts": {"vectors": 1},
        }
        for index in range(student_count)
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"students": students}), encoding="utf-8")


def benchmark_size(student_count: int, updates: int) -> dict[str, float | int]:
    with tempfile.TemporaryDirectory(prefix="learnpath-benchmark-") as temp_dir:
        snapshot = Path(temp_dir) / "students.json"
        _seed_snapshot(snapshot, student_count)
        store = StudentStateStore(snapshot)
        app = create_app(store=store)
        submit = _route(app, "/attempt", "POST")

        # Warm up Python and the endpoint before collecting timings.
        for index in range(min(10, updates)):
            submit(
                AttemptRequest(
                    user_id=f"benchmark-{index % student_count}",
                    skill_id="vectors",
                    correct=bool(index % 2),
                )
            )

        samples_ms: list[float] = []
        for index in range(updates):
            started = time.perf_counter_ns()
            submit(
                AttemptRequest(
                    user_id=f"benchmark-{index % student_count}",
                    skill_id="vectors",
                    correct=bool(index % 2),
                )
            )
            samples_ms.append((time.perf_counter_ns() - started) / 1_000_000)

    average_ms = float(np.mean(samples_ms))
    return {
        "students": student_count,
        "updates_measured": updates,
        "average_latency_ms": average_ms,
        "p95_latency_ms": float(np.percentile(samples_ms, 95)),
        "updates_per_second": 1000.0 / average_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--students",
        nargs="+",
        type=int,
        default=[100, 500, 1000],
        help="Existing student counts to benchmark (default: 100 500 1000).",
    )
    parser.add_argument(
        "--updates",
        type=int,
        default=200,
        help="Timed updates per student count (default: 200).",
    )
    args = parser.parse_args()
    if args.updates < 1 or any(count < 1 for count in args.students):
        parser.error("student counts and updates must be positive")

    results = [benchmark_size(count, args.updates) for count in args.students]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "api_scaling.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    figure, left = plt.subplots(figsize=(8, 5))
    students = [int(row["students"]) for row in results]
    throughput = [float(row["updates_per_second"]) for row in results]
    p95 = [float(row["p95_latency_ms"]) for row in results]
    left.plot(students, throughput, marker="o", color="#1769aa")
    left.set_xlabel("Existing students in saved state")
    left.set_ylabel("Updates per second", color="#1769aa")
    left.tick_params(axis="y", labelcolor="#1769aa")
    right = left.twinx()
    right.plot(students, p95, marker="s", color="#d84315")
    right.set_ylabel("p95 update latency (ms)", color="#d84315")
    right.tick_params(axis="y", labelcolor="#d84315")
    left.set_title("LearnPath update performance as student count grows")
    left.grid(True, alpha=0.25)
    figure.tight_layout()
    plot_path = OUTPUT_DIR / "api_scaling.png"
    figure.savefig(plot_path, dpi=160)
    plt.close(figure)

    print("Students | Updates/s | Average ms | p95 ms")
    for row in results:
        print(
            f"{row['students']:>8} | {row['updates_per_second']:>9.2f} | "
            f"{row['average_latency_ms']:>10.3f} | {row['p95_latency_ms']:>6.3f}"
        )
    print(f"\nSaved results: {csv_path.relative_to(ROOT)}")
    print(f"Saved plot:    {plot_path.relative_to(ROOT)}")
    print("Measurements include update logic, recommendations, and snapshot writes;")
    print("they exclude HTTP network and browser time.")


if __name__ == "__main__":
    main()
