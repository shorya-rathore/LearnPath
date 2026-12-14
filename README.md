# LearnPath

LearnPath is an independent adaptive learning and knowledge-tracing project. It will estimate student understanding, predict future performance, and recommend what to practise next. The project is inspired by the educational analytics domain of an internship; it is not a company project and will use public and synthetic data only.

The first development step is to inspect the ASSISTments mathematics dataset and understand its terms, schema, and quality before modelling. A synthetic physics dataset will be used separately to validate models where the true mastery is known.

## Project status

Steps 0–5 and Step 7 are implemented. The Step 6 early-warning module predicts low future accuracy from a student's first N answers. See [`docs/design_notes.md`](docs/design_notes.md) for modelling decisions and data notes.

## Current benchmark

On held-out students, the test results are:

| Dataset | Method | AUC (higher is better) | Log loss (lower is better) | Brier (lower is better) |
| --- | --- | ---: | ---: | ---: |
| ASSISTments | Skill average | 0.635 | 0.621 | 0.215 |
| ASSISTments | Logistic regression | 0.726 | 0.566 | 0.191 |
| ASSISTments | BKT | 0.718 | 0.588 | 0.198 |
| Synthetic physics | Skill average | 0.544 | 0.664 | 0.236 |
| Synthetic physics | Logistic regression | 0.761 | 0.573 | 0.192 |
| Synthetic physics | BKT | 0.767 | 0.544 | 0.183 |

Logistic regression leads on ASSISTments; BKT leads on the synthetic data generated with BKT-like rules. These scores measure answer prediction, not whether students learn more. The full validation and test metrics and calibration plots are in `reports/`.

To reproduce the comparison after preparing the local dataset, activate the project's Python environment and run:

```powershell
python scripts/run_experiments.py
```

The raw and processed ASSISTments data are kept local and are not included in Git.

## Early warning experiment

Here, "at risk" means scoring below 50% on the next 20 unique practice events. On held-out students, the logistic model's AUC was 0.739 after 5 attempts, 0.783 after 10, 0.829 after 20, and 0.845 after 30. The simple early-accuracy baseline was slightly stronger at 30 attempts (AUC 0.849). Only students with enough observed events for both the early window and 20 future answers are included; the test sample falls from 375 students at 5 attempts to 233 at 30. The data has no timestamps, so this experiment cannot measure dropout timing. Full results and the early-warning plot are in `reports/`.

## API and dashboard demo

Start the local service from the project folder:

```powershell
python -m uvicorn learnpath.api:app --reload
```

Open `http://127.0.0.1:8000/` for the practice demo or `http://127.0.0.1:8000/docs` to try the API. `POST /attempt` accepts a learner ID, a physics concept ID, and whether the answer was correct. `GET /mastery/{user_id}` shows saved mastery; `GET /recommend/{user_id}` suggests ready concepts. Student state is kept in memory and written to a local JSON snapshot under ignored `data/state/`.

This demo currently uses the documented default BKT probabilities rather than parameters fitted for each concept. It uses the small physics concept graph and is intended for local demonstration.

