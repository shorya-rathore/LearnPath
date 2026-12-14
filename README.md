# LearnPath

LearnPath is an independent adaptive learning and knowledge-tracing project. It will estimate student understanding, predict future performance, and recommend what to practise next. The project is inspired by the educational analytics domain of an internship; it is not a company project and will use public and synthetic data only.

The first development step is to inspect the ASSISTments mathematics dataset and understand its terms, schema, and quality before modelling. A synthetic physics dataset will be used separately to validate models where the true mastery is known.

## Project status

Steps 0–5 are implemented. The current benchmark compares three ways to predict a student's next answer. See [`docs/PROJECT_STATE.md`](docs/PROJECT_STATE.md) for the handoff and [`docs/design_notes.md`](docs/design_notes.md) for modelling decisions and data notes.

## Current benchmark

On the held-out ASSISTments test students, the skill-average baseline reached AUC 0.635, logistic regression reached 0.726, and BKT reached 0.718. Logistic regression had the lowest log loss (0.566); BKT was close (0.588). Higher AUC and lower log loss/Brier score are better. These are answer-prediction results, not a measurement of learning improvement. The metrics and calibration chart are in `reports/`.

To reproduce the comparison after preparing the local dataset, activate the project's Python environment and run:

```powershell
python scripts/run_experiments.py
```

The raw and processed ASSISTments data are kept local and are not included in Git.

