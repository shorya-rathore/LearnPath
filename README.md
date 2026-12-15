# LearnPath

LearnPath is an adaptive learning and knowledge-tracing demo. It estimates a learner's mastery from practice answers, predicts answer correctness, and recommends concepts that are ready to practise. It combines a data-analysis pipeline, Bayesian Knowledge Tracing (BKT), an early-warning experiment, a prerequisite graph, a FastAPI service, and a small browser dashboard.

## Project status

The core project (Steps 0–10) is implemented. Step 9 was built and run in Docker Desktop on Windows. Step 10 measures local update performance as the saved student count grows. Optional model and C++ extensions are not part of the core plan.

## Features

- Prepares the ASSISTments 2009–2010 skill-builder dataset and makes deterministic student-level train/validation/test splits.
- Compares a per-skill average, a history-based logistic regression, and BKT on held-out students.
- Simulates physics practice with hidden mastery states for controlled model checks.
- Estimates early risk of low future accuracy from a learner's first N answers.
- Tracks mastery with BKT and recommends prerequisite-ready physics concepts.
- Provides a FastAPI service and a browser practice dashboard. Student state is saved to a local JSON snapshot.
- Includes GitHub Actions checks, Docker support, and a performance benchmark.

## Model results

On held-out ASSISTments students:

| Method | AUC (higher is better) | Log loss (lower is better) | Brier (lower is better) |
| --- | ---: | ---: | ---: |
| Skill average | 0.635 | 0.621 | 0.215 |
| Logistic regression | 0.726 | 0.566 | 0.191 |
| BKT | 0.718 | 0.588 | 0.198 |

On held-out synthetic physics students:

| Method | AUC (higher is better) | Log loss (lower is better) | Brier (lower is better) |
| --- | ---: | ---: | ---: |
| Skill average | 0.544 | 0.664 | 0.236 |
| Logistic regression | 0.761 | 0.573 | 0.192 |
| BKT | 0.767 | 0.544 | 0.183 |

The logistic model performs best on ASSISTments; BKT performs best on synthetic data generated with BKT-like rules. These are answer-prediction results, not evidence that the system improves learning.

## Early-warning results

“At risk” means scoring below 50% on the next 20 unique practice events. Held-out AUC for the logistic warning model was 0.739, 0.783, 0.829, and 0.845 after 5, 10, 20, and 30 attempts. The early-accuracy baseline reached 0.737, 0.777, 0.807, and 0.849. The dataset has no timestamps, so it cannot support a reliable estimate of dropout timing.

## Run locally with Python

Use Python 3.11. From the project folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m uvicorn learnpath.api:app --reload
```

Open `http://127.0.0.1:8000/` for the dashboard or `http://127.0.0.1:8000/docs` for interactive API documentation. Stop the server with **Ctrl+C**.

## Run with Docker

With Docker Desktop running, use the project folder in PowerShell:

```powershell
docker compose up --build
```

Open `http://localhost:8000/`. Stop with **Ctrl+C**. The Compose named volume keeps student progress when the container is stopped and started again. To start the already-built image later, run `docker compose up`.

## Tests and code checks

```powershell
ruff check .
pytest
```

GitHub Actions runs these checks on pushes and pull requests.

## Performance benchmark

Run from the project folder:

```powershell
python benchmarks/benchmark_api.py
```

The script calls the same answer route handler as the API and measures BKT update, recommendation, locking, and atomic JSON snapshot-write time. It reports updates per second and p95 latency at 100, 500, and 1,000 existing students. It excludes HTTP network and browser time. Results and a plot are written under `reports/benchmark/`. Use `--students 100 500 1000 --updates 200` to choose the default run explicitly.

Measured on one local Windows development machine:

| Existing students | Updates per second | Average update (ms) | p95 update (ms) |
| ---: | ---: | ---: | ---: |
| 100 | 272.92 | 3.664 | 5.601 |
| 500 | 114.21 | 8.756 | 11.611 |
| 1,000 | 74.96 | 13.341 | 17.675 |

These figures depend on the machine and disk. Each update rewrites the full local JSON snapshot, so update time increases as the saved student count grows. This is a small local demo, not a production load test.

## Data and limitations

- Raw and processed data are kept locally under `data/` and are not included in Git. Download the dataset separately using `python scripts/download_data.py` and check the source terms before use or redistribution.
- The ASSISTments source page did not show a formal license during project review. The source requests that publications cite its dataset page and the relevant ASSISTments paper.
- The selected dataset has no timestamp. `order_id` is used only as an ordering proxy.
- Rows with multiple skill tags are expanded, so the same answer can count once for each tagged skill.
- The dashboard uses the synthetic physics graph and default BKT probabilities, not parameters fitted for every concept.
- The at-risk model predicts low future accuracy, not dropout, and is not a validated intervention.
- Recommendations follow a deterministic prerequisite and mastery rule; they are not experimentally validated interventions.

## Project notes

See [`docs/design_notes.md`](docs/design_notes.md) for data findings, modeling choices, and implementation details. Dataset metrics, calibration plots, early-warning results, and benchmark outputs are under `reports/`.
