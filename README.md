# capstone-predictive-maintenance

ML Zoomcamp 2026 - Capstone 1: Predicting CNC machine failure from sensor data.

End-to-end ML project: predicting imminent machine failures from milling-machine telemetry (AI4I 2020 dataset). The final model (Random Forest) is served as a web service (FastAPI) and packaged with Docker.

**Live service:** https://capstone-pm-bogdan1102.onrender.com - `GET /health`, `POST /predict` (free tier: the first request after 15 min of inactivity may take up to a minute)

## Problem

Unexpected machine failures stop production and are expensive to repair.

**Goal:** flag machines that are about to fail, from operational telemetry (temperatures, rotational speed, torque, tool wear), so maintenance can be scheduled before the breakdown. Because a missed failure is much costlier than a false alarm, the model should favour recall on the failure class while keeping precision high enough that alerts are actionable.

## Dataset

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI Machine Learning Repository, CC BY 4.0).

- 10,000 rows, 14 columns; each row is one machine's operating snapshot
- Product types: L (60%), M (30%), H (10%)
- Target: `machine_failure` - 339 positives (3.39%), heavily imbalanced
- The five failure-mode flags (TWF/HDF/PWF/OSF/RNF) describe what broke, which is unknown at prediction time, so they are excluded as leakage

> S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications", Third International Conference on Artificial Intelligence for Industries (AI4I 2020), 2020.

## Approach

1. **EDA** - no missing values or duplicates; failures concentrate at the extremes of the torque × rpm operating envelope; the failure rate is highest for low-quality machines (L 3.9% / M 2.8% / H 2.1%).
2. **Feature engineering** - dropped IDs and leakage columns; added:
   - `temp_diff` = process temperature − air temperature
   - `power_kw` = torque × rpm × 2π / 60 / 1000
   - `strain` = tool wear × torque
3. **Split** - 60/20/20, stratified on the target (train 6,000 rows / 203 failures, validation 2,000 / 68, test 2,000 / 68).
4. **Model comparison** - five models, evaluated on the validation set:

   | Model | ROC-AUC | PR-AUC |
   |---|---|---|
   | Logistic Regression | 0.921 | 0.435 |
   | Decision Tree | 0.909 | 0.772 |
   | Random Forest | 0.967 | **0.843** |
   | LightGBM | 0.968 | 0.840 |
   | XGBoost | **0.976** | 0.828 |

5. **Tuning** - `RandomizedSearchCV` (40 iterations, 5-fold, `average_precision`) on XGBoost and Random Forest. Tuned XGBoost (validation PR-AUC 0.831) did not beat the baseline Random Forest (0.843), so by the pre-declared selection rule the Random Forest was tuned too. It reached the best validation PR-AUC (0.858) and was chosen.
6. **Threshold** - of the values checked on validation, recall ≥ 0.85 is first met at 0.05, where precision drops to 0.37 (102 false alarms on 2,000 machines). The F1-maximizing threshold, **0.40**, was kept instead (validation recall 0.750, precision 0.927).

## Final model and results

Random Forest: `n_estimators=500`, `max_features=0.5`, `min_samples_leaf=1`, `max_depth=None`, `max_samples=None`, `class_weight="balanced_subsample"` (5-fold CV PR-AUC 0.900).

Refit on train + validation and evaluated on the held-out test set at threshold 0.40:

| Metric | Value |
|---|---|
| ROC-AUC | 0.985 |
| PR-AUC | 0.885 |
| Recall (failures) | 0.809 |
| Precision (failures) | 0.965 |
| F1 | 0.880 |

| | Predicted OK | Predicted FAIL |
|---|---|---|
| **Actual OK** | 1930 | 2 |
| **Actual FAIL** | 13 | 55 |

- Only 2 false alarms out of 1,932 actual-OK cases, and 55 of 68 real failures caught.
- Missed failures are mostly TWF (tool wear) events - 9 of 13 - whose failure time is randomly distributed (200–240 min of wear) in this dataset.
- With only 68 test failures, the 95% confidence interval for recall is roughly 0.70–0.89.
- Engineered features carry ~37% of total importance (`power_kw` 0.18, `strain` 0.11, `temp_diff` 0.08), alongside rotational speed (0.23), torque (0.19) and tool wear (0.15).

The deployed `model.bin` is produced by `train.py`, which fits the same configuration on all 10,000 rows.

## Running the project

Requires Python 3.14. `train.py` and the service need only `[packages]`; notebook dependencies live in `[dev-packages]`. Run all commands from the repo root.

### Local

```bash
# create the virtual environment and install the locked dependencies
pip install pipenv
pipenv install --dev

# activate the environment
pipenv shell

# retrain (writes model.bin)
python train.py

# serve locally
uvicorn predict:app --host 0.0.0.0 --port 9696
```

### Docker

```bash
docker build -t capstone-pm:latest .
docker run -it --rm -p 9696:9696 capstone-pm:latest
```

### Smoke test

With the container or the local server running, in another terminal:

```bash
pipenv run python smoke_test.py
```

### Example request

```bash
curl -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  -d '{"type": "L", "air_temperature": 299.0, "process_temperature": 309.0, "rotational_speed": 1350, "torque": 52.0, "tool_wear": 220}'
```

Response:

```json
{"failure_probability": 0.836, "failure_prediction": 1, "model_version": "1.0.0"}
```

Out-of-range values or an unknown `type` return HTTP 422.

## Cloud deployment (Render)

The service is deployed on [Render](https://render.com) as a Docker web service. `render.yaml` describes the service: it builds the image from the `Dockerfile` and uses `/health` as the health check. Render provides the `PORT` variable, which the container reads at startup.

To deploy your own copy:

1. Fork this repository and sign in to Render with GitHub.
2. Choose **New > Blueprint** and select the repository.
3. Review the service defined in `render.yaml` and apply the Blueprint.
4. When the deploy finishes, test the public URL shown by Render.

Test the live service:

```bash
curl https://capstone-pm-bogdan1102.onrender.com/health

curl -X POST https://capstone-pm-bogdan1102.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"type": "L", "air_temperature": 299.0, "process_temperature": 309.0, "rotational_speed": 1350, "torque": 52.0, "tool_wear": 220}'
```

## Repository structure

```text
├── data/ai4i2020.csv     # dataset (UCI AI4I 2020)
├── notebook.ipynb        # EDA, model selection, tuning, evaluation
├── train.py              # trains the final model, saves model.bin
├── predict.py            # FastAPI service (/health, /predict)
├── smoke_test.py         # end-to-end test of the running service
├── model.bin             # trained pipeline + threshold (v1.0.0)
├── Dockerfile
├── render.yaml           # Render deployment (Blueprint)
├── Pipfile / Pipfile.lock
└── README.md
```
