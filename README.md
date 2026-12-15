# LearnPath

**An adaptive practice and knowledge-tracing platform**

I built LearnPath to explore how interaction data can estimate student knowledge and guide future practice. I combined experiments on the ASSISTments mathematics dataset with a controlled physics simulator, then applied Bayesian Knowledge Tracing (BKT) in an interactive service.

## Overview

I prepare student-level datasets, compare answer-prediction models, and evaluate early-warning signals. I use a prerequisite graph to support practice recommendations. My FastAPI service records answers, updates estimated mastery, saves learner progress, and suggests concepts for further practice. I also built a lightweight browser dashboard to try the service.

I use a synthetic physics simulator with known hidden mastery states to check the BKT implementation. For real-data evaluation, I hold out students from training to reduce data leakage.

## Model evaluation

Results on held-out ASSISTments students:

| Model | AUC ↑ | Log loss ↓ | Brier score ↓ |
| --- | ---: | ---: | ---: |
| Per-skill average | 0.635 | 0.621 | 0.215 |
| History-based logistic regression | 0.726 | 0.566 | 0.191 |
| Bayesian Knowledge Tracing | 0.718 | 0.588 | 0.198 |

Results on held-out synthetic physics students:

| Model | AUC ↑ | Log loss ↓ | Brier score ↓ |
| --- | ---: | ---: | ---: |
| Per-skill average | 0.544 | 0.664 | 0.236 |
| History-based logistic regression | 0.761 | 0.573 | 0.192 |
| Bayesian Knowledge Tracing | 0.767 | 0.544 | 0.183 |

The logistic model performs best on ASSISTments, while BKT performs best on the synthetic data generated with BKT-like rules. These results measure prediction of answers, not learning gains.

## Early-warning analysis

The analysis defines an at-risk outcome as below 50% correct on the next 20 unique practice events. A logistic model uses only a student's first 5, 10, 20, or 30 attempts. Held-out AUC is 0.739, 0.783, 0.829, and 0.845 at those cutoffs. A baseline based on early accuracy scores 0.737, 0.777, 0.807, and 0.849. The data has no timestamps, so this analysis does not measure dropout timing.

## Interactive demo

The dashboard records correct or incorrect answers and displays estimated mastery and suggested practice. The API provides:

| Route | Purpose |
| --- | --- |
| `POST /attempt` | Record an answer and update mastery |
| `GET /mastery/{user_id}` | Retrieve a learner's progress |
| `GET /recommend/{user_id}` | Retrieve practice recommendations |
| `GET /concepts` | List concepts in the demo graph |

The demo uses a 13-concept synthetic physics graph and default BKT probabilities. Learner progress is saved in a
local JSON snapshot. In this interactive demo, I use BKT without forgetting, with a chance to learn on every
attempt. An incorrect answer may not always lower mastery, and repeated incorrect answers settle at a non-zero
floor. This is a model assumption, not a claim that a learner cannot forget material in real life.

## Architecture

- `src/learnpath/`: preprocessing, BKT, graph validation, recommendation, evaluation, risk analysis, persistence, and API logic.
- `simulator/`: physics concept graph and synthetic student generator.
- `scripts/`: data exploration, preparation, model evaluation, and analysis tools.
- `static/`: browser dashboard.
- `tests/`: automated checks for the pipeline, models, recommendations, simulator, and API.
- `benchmarks/`: performance benchmark scripts.
- `reports/`: generated evaluation tables and figures.

## Visual results

### ASSISTments answer prediction calibration

![Calibration plot for ASSISTments test predictions](reports/step5_calibration_assistments.png)

### Synthetic physics answer prediction calibration

![Calibration plot for synthetic physics test predictions](reports/step5_calibration_synthetic.png)

### Early-warning performance

![Early-warning performance by number of initial attempts](reports/step6_at_risk_early_warning.png)

### Update throughput and latency as student count grows

![LearnPath update performance benchmark](reports/benchmark/api_scaling.png)

The benchmark includes answer updating, recommendations, and atomic JSON snapshot writes. It excludes HTTP network and browser time. On one Windows development machine, throughput was 272.92 updates/s with 100 existing students, 114.21 with 500, and 74.96 with 1,000; corresponding p95 update latencies were 5.601 ms, 11.611 ms, and 17.675 ms. These are local measurements, not production capacity claims.

## Run locally

Requires Python 3.11. In PowerShell, from the repository folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m uvicorn learnpath.api:app --reload
```

Open `http://127.0.0.1:8000/` for the dashboard or `http://127.0.0.1:8000/docs` for API documentation. Stop the server with **Ctrl+C**.

### Run with Docker

With Docker Desktop running:

```powershell
docker compose up --build
```

Open `http://localhost:8000/`. The Compose volume preserves learner progress across container restarts. Stop with **Ctrl+C**; start again with `docker compose up`.

#### Reset saved demo data

If I want to clear all learner progress saved by the Docker demo, I run these commands from the repository folder:

```powershell
docker compose down -v
docker compose up
```

The first command removes the Compose volume that stores progress for every learner. This permanently deletes the saved demo records and cannot be undone. In this project, that is the `learnpath_state` volume.

### Run checks and benchmark

```text
ruff check .
python -m pytest
python benchmarks/benchmark_api.py
```

The checks work across operating systems when run inside the project's Python environment. I configured GitHub Actions to run Ruff and pytest on pushes and pull requests. The benchmark writes a CSV and plot under `reports/benchmark/`; options such as student counts and updates per size are available with `python benchmarks/benchmark_api.py --help`.

## Data and limitations

The ASSISTments data contains no verified timestamps; `order_id` is used as an ordering proxy. Multi-skill responses are expanded to one row per skill and therefore may contribute to multiple skill-level measurements. The risk model predicts low future accuracy rather than dropout, and neither the risk model nor the deterministic prerequisite-aware recommender has been validated as an educational intervention. The interactive demo uses default BKT parameters, not per-concept parameters fitted from the real dataset.

Raw, processed, and generated student data are kept locally and excluded from Git. To get the dataset, download **`skill_builder_data_corrected_collapsed.csv`** from the [official ASSISTments Skill Builder 2009–2010 data page](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010), then place it at `data/raw/skill_builder_data_corrected_collapsed.csv`. The source offers the corrected file through Google Drive; use the corrected, collapsed version described on that page. Check the source's data-use terms before reuse or redistribution. Publications using the dataset should cite the source page and the ASSISTments research paper.

Detailed data findings and modeling decisions are documented in [`docs/design_notes.md`](docs/design_notes.md).
