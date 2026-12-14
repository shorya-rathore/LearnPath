# Design notes

Record dataset findings, modelling decisions, and implementation trade-offs here as the project develops.

## ASSISTments source review

- Official source: https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010
- The dataset contains mathematics learning interactions.
- The source reports duplicate rows in the original files and provides a corrected version with one row per student-problem. Multiple skill tags are combined in that row.
- The source asks publications using this data to include the dataset page URL and recommends citing Feng, Heffernan, and Koedinger (2009).
- License: I could not find a formal license on the source page. Confirm usage terms before redistributing the data.
- Planned file: the corrected, skill-collapsed CSV.

## Initial ASSISTments exploration

- File: corrected, skill-collapsed 2009–2010 CSV.
- Size: 346,860 rows and 31 columns.
- Students: 4,217.
- Exact duplicate rows: 0.
- Missing student IDs: 0.
- Missing skill IDs: 63,755.
- Correct-answer rate overall: 64.5%.
- Attempts per student: median 23, average 82.3, maximum 1,383. The high maximum makes the average much larger than the median.
- `Unnamed: 0` is a row number from 1 to 346,860, not a learning feature.
- `skill_id` may list multiple skills in one row. Splitting the combined labels produced 123 individual IDs.
- In the 10 most common skills shown, correct rates ranged from 49.0% to 79.2%. Multi-skill rows contribute to each listed skill's rate.
- After splitting multi-skill rows for profiling, 123 individual skill IDs were found. Twenty-nine skills occur for fewer than 50 students; the other 94 meet the plan's example threshold. The most common skills have 412–1,353 students, while the rarest have only 1–5 attempts. A multi-skill response is counted once under each skill it lists.
- `scripts/explore_data.py` reproduces the main dataset and skill-coverage summaries. It reads the raw CSV using `cp1252` encoding and does not modify it.

## Interaction ordering

- `order_id` is present on every row and is unique across all 346,860 rows.
- The CSV's stored row order is not a reliable sequence: 2,907 of 4,217 students have rows that are not already increasing by `order_id`.
- The selected file has no timestamp column, and the official data page does not define `order_id` as a timestamp. We will use numeric `order_id` as a reproducible within-student ordering convention, while describing it as an order proxy rather than verified wall-clock time.

## Cleaning pipeline and splits

- `src/learnpath/preprocess.py` drops exact duplicate rows and rows missing `user_id`, `skill_id`, `order_id`, or a valid binary `correct` value. It expands each combined skill tag into one skill per row, filters skills with fewer than 50 distinct students, and sorts by `user_id`, numeric `order_id`, and `skill_id`.
- Multi-skill assumption: a response to a problem tagged with multiple skills is treated as evidence for each listed skill. This preserves those records, but repeats that response in skill-level data and can give multi-tagged problems extra weight in later model metrics.
- The pipeline makes deterministic student-held-out splits (seed 42): train 2,897 students / 236,463 rows; validation 414 / 32,868; test 828 / 65,571. No student appears in more than one split.
- The processed files contain 334,902 expanded skill-level rows from 4,139 students. They are written to `data/processed/{train,validation,test}.csv`, which is ignored by Git. The original raw CSV remains unchanged and untracked.
- The cleaning and split tests pass; Ruff reports no issues.

## Synthetic physics simulator

- `simulator/physics_graph.json` defines 13 concepts in a prerequisite DAG. `src/learnpath/graph.py` uses Kahn's algorithm to return a prerequisite-first order and reject cycles or unknown prerequisite IDs.
- `simulator/simulate.py` starts each student with independent concept mastery at 0.25. It only schedules concepts after their prerequisites are mastered. Correctness uses `P(correct | known) = 1 - slip` and `P(correct | unknown) = guess`; an unknown concept becomes known after practice with probability `learn`.
- Default generation parameters are prior 0.25, learn 0.20, guess 0.20, and slip 0.10. The simulator uses the same parameters for every student and concept; it is a controlled validation dataset, not a realistic model of all student variation.
- The default run generated 120,000 interactions (2,000 students × 60 attempts), plus a separate hidden-state CSV. Observed counts estimated guess 0.1977, slip 0.1011, and learning 0.2001; observed correctness 0.6112 was close to the state-based expected rate 0.6128.
- Synthetic output is written under `data/synthetic/` and ignored by Git, so hidden mastery labels are not pushed with source code.
- Simulator and pipeline tests pass (10 total); Ruff passes.

## Bayesian Knowledge Tracing

- `src/learnpath/bkt.py` implements the manual one-answer mastery update. Bayes' rule first updates mastery from the answer's likelihood; the learning transition then applies `P(L)_next = P(L)_posterior + (1 - P(L)_posterior) * T`.
- Prediction before an answer is `P(correct) = P(L) * (1 - S) + (1 - P(L)) * G`.
- Parameter fitting uses the two-state hidden Markov model: unknown students can transition to known with probability `T`, known mastery persists, and answer likelihoods are `G` / `1-G` when unknown and `1-S` / `S` when known. Forward-backward EM is computed in log-space, with multiple random starts; guess is constrained below 0.3 and slip below 0.1 to reduce label switching.
- The fitter batches equal-length student sequences for speed and can fit one model per skill with `fit_bkt_by_skill`.
- On 1,200 synthetic single-skill students, true parameters `(initial, learn, guess, slip) = (0.20, 0.12, 0.18, 0.07)` were estimated as `(0.2071, 0.1173, 0.1874, 0.0673)`. Log-likelihood rose from -12,000.21 to -11,568.44 in 9 EM iterations.
- The complete suite passes (19 tests); Ruff passes.

## Step 5: held-out model comparison

- `src/learnpath/features.py` builds per-event history features. For a student's `order_id`, all skill rows belonging to that event receive features before any answer from that event updates the counters. This prevents a multi-skill row from leaking its answer into another row for the same problem.
- `src/learnpath/evaluate.py` reports AUC, log loss, and Brier score, and replays BKT on held-out students by predicting before updating mastery with each answer.
- `scripts/run_experiments.py` compares a per-skill training average, a logistic model using skill ID and past skill/student history, and per-skill BKT. Models are fitted using training students only; validation and test students are disjoint from training.
- On the 65,571-row held-out test split: skill average AUC 0.6350 / log loss 0.6207 / Brier 0.2154; logistic AUC 0.7263 / log loss 0.5665 / Brier 0.1912; BKT AUC 0.7181 / log loss 0.5879 / Brier 0.1979. Higher AUC and lower log loss/Brier are better. Here the logistic model ranks answers and estimates probabilities best, while BKT is close and explicitly tracks changing mastery.
- Validation results were similar: skill average AUC 0.6244, logistic 0.7146, BKT 0.7016. Results are in `reports/step5_metrics.csv`; `reports/step5_calibration.png` plots test probability calibration.
- Metrics are calculated on expanded skill-level rows, so a single multi-skill problem contributes one row for each skill. `order_id` is the dataset's ordering proxy, not a verified timestamp. Results are predictive comparisons on this split, not evidence that the project improves learning outcomes.
- The BKT experiment used two random starts and up to 40 EM rounds per skill to keep the run manageable. The same fixed student split and fitted training models are used for the reported validation and test metrics.
- Step 5 also evaluates the simulator's 120,000 synthetic interactions using a deterministic student-held-out 70/10/20 split. On the 24,000-row test split, skill average scored AUC 0.5438 / log loss 0.6640 / Brier 0.2356; logistic regression 0.7613 / 0.5728 / 0.1918; BKT 0.7665 / 0.5444 / 0.1833. BKT performs best on these synthetic logs, which were generated from BKT-like learning rules.
- The combined results table is `reports/step5_metrics.csv`; separate calibration plots are saved for ASSISTments and synthetic test splits. Hidden synthetic mastery states are not used as model features or labels in this answer-prediction evaluation.

## Step 7: prerequisite-aware recommendations

- `src/learnpath/recommender.py` accepts per-concept mastery estimates and the prerequisite graph, then returns ready-to-practise concepts ordered by lowest estimated mastery.
- A prerequisite is considered ready at the configured mastery threshold (default 0.8). Concepts missing from the mastery map default to 0.0, so they are treated as not yet demonstrated. A concept cannot be recommended until all its prerequisites meet the threshold.
- Ties use prerequisite-first graph order for repeatable recommendations. Each result includes an estimated mastery, priority score (`1 - mastery`), and a plain-language explanation.
- The function validates the threshold, mastery probabilities, recommendation limit, and graph structure. The graph cycle/unknown prerequisite checks are shared with the existing graph utility.
- This is a deterministic recommendation rule, not yet a personalized or experimentally validated intervention. It will be connected to the API and student state in later steps.

## Step 6: early at-risk warning

- `src/learnpath/at_risk.py` predicts low future performance from only the first N answers. The label is fewer than 50% correct on the next 20 unique interaction events. N is evaluated at 5, 10, 20, and 30.
- The cleaned table expands multi-skill answers to multiple rows. For this analysis, rows with the same student and `order_id` are collapsed to one attempt before making windows, so one problem is counted once.
- Features include accuracy in the first N answers, recent accuracy, change between the early halves, and longest incorrect streak. The logistic model is trained on the existing training-student split and evaluated on held-out test students. A simple rule using only the first-N accuracy is included as a baseline.
- Test AUC for the logistic model was 0.739, 0.783, 0.829, and 0.845 after 5, 10, 20, and 30 attempts respectively. The early-accuracy baseline had AUC 0.737, 0.777, 0.807, and 0.849. The model improves ranking over the baseline through 20 attempts; at 30 attempts the simple baseline is slightly higher.
- Test eligible-student counts shrink from 375 at 5 attempts to 233 at 30 because each student must have at least N+20 observed attempts. This limits how representative the longer-window results are.
- At-risk prevalence was about 20% in these eligible test samples. The chart and full metrics are `reports/step6_at_risk_early_warning.png` and `reports/step6_at_risk_metrics.csv`.
- The source has no timestamps or session gaps, so it cannot reliably identify dropout or time-based disengagement. This module predicts low future accuracy, not dropout. It is an offline warning experiment, not a validated student intervention.

## Step 8: API and dashboard demo

- `src/learnpath/api.py` exposes `POST /attempt`, `GET /mastery/{user_id}`, and `GET /recommend/{user_id}`. It also exposes `GET /concepts` to fill the dashboard's concept selector and `GET /` for the simple HTML page.
- An attempt's predicted chance of correctness is calculated before the answer is used. The response is then used to update BKT mastery. This preserves the correct predict-then-update order.
- `src/learnpath/store.py` stores student state in a thread-safe in-memory dictionary and writes an atomic JSON snapshot to ignored `data/state/students.json`. State reloads when the app starts again.
- The demo uses the 13-concept synthetic physics DAG and the default BKT parameters (initial mastery 0.25, learn 0.20, guess 0.20, slip 0.10), not per-concept estimates fitted from ASSISTments.
- The dashboard at `static/index.html` lets a user enter a learner ID, choose a concept, record a correct/incorrect answer, and view mastery and recommendations.
- The API handler logic, snapshot reload, OpenAPI route schema, concept validation, and dashboard content are covered by tests. The desktop test environment's FastAPI TestClient hangs while starting its local socket, so automated tests invoke registered route handlers directly instead of sending HTTP requests. A live-server smoke test remains useful on the user's machine.

## Step 9: CI and Docker

- `.github/workflows/ci.yml` runs on pushes and pull requests using Python 3.11. It installs the package with development dependencies, runs Ruff, then runs pytest.
- `Dockerfile` installs LearnPath, includes the physics graph and dashboard, creates a non-root runtime user, and starts Uvicorn on port 8000.
- `compose.yaml` maps port 8000 and mounts a named volume for `/app/data/state`, so demo progress survives container restarts. Start the service from the repo with `docker compose up --build`; stop it with Ctrl+C.
- `.dockerignore` excludes virtual environments, raw/processed/synthetic data, reports, and the local project handoff from the build context.
- Local Ruff and pytest checks pass. Docker is not installed in the current development environment, so the image and Compose service have not yet been built or run locally; verify them on a machine with Docker Desktop or through GitHub before calling Step 9 fully checked.
