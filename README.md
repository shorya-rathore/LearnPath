# LearnPath

LearnPath is an independent adaptive learning and knowledge-tracing project. It will estimate student understanding, predict future performance, and recommend what to practise next. The project is inspired by the educational analytics domain of an internship; it is not a company project and will use public and synthetic data only.

The first development step is to inspect the ASSISTments mathematics dataset and understand its terms, schema, and quality before modelling. A synthetic physics dataset will be used separately to validate models where the true mastery is known.

## Project status

Steps 0–5 are complete, and the concept graph/recommender from Step 7 is implemented. Step 6 (at-risk prediction) remains. The benchmark compares three ways to predict a student's next answer. See [`docs/design_notes.md`](docs/design_notes.md) for modelling decisions and data notes.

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

