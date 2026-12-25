# apstone-predictive-maintenance
ML Zoomcamp 2026 — Capstone 1: Predicting CNC machine failure from sensor data.

End-to-end ML project: predicting imminent machine failures from milling-machinetelemetry (AI4I 2020 dataset). The final model (Random Forest) is served as aweb service (FastAPI) and packaged with Docker.

Live service: https://capstone-pm-bogdan1102.onrender.com — GET /health, POST /predict(free tier: first request after 15 min of inactivity may take up to a minute)

Problem
Unexpected machine failures stop production and are expensive to repair.Goal: flag machines that are about to fail, from operational telemetry(temperatures, rotational speed, torque, tool wear), so maintenance can bescheduled before the breakdown. Because a missed failure is much costlierthan a false alarm, the model must prioritize recall on the failure classwhile keeping precision high enough that alerts are actionable.

Dataset
AI4I 2020 Predictive Maintenance Dataset(UCI Machine Learning Repository, CC BY 4.0).

10,000 rows, 14 columns; each row is one machine's operating snapshot
Product types: L (60%), M (30%), H (10%)
Target: machine_failure — 339 positives (3.39%), heavily imbalanced
The five failure-mode flags (TWF/HDF/PWF/OSF/RNF) describe what broke,which is unknown at prediction time, so they are excluded as leakage
S. Matzka, "Explainable Artificial Intelligence for Predictive MaintenanceApplications", Third International Conference on Artificial Intelligencefor Industries (AI4I 2020), 2020.

Approach
EDA — no missing values or duplicates; failures concentrate at theextremes of the torque x rpm operating envelope; failure rate is highestfor low-quality machines (L 3.9% / M 2.8% / H 2.1%).
Feature engineering — dropped IDs and leakage columns; addedtemp_diff (process - air temperature), power_kw(torque x rpm x 2pi / 60 / 1000) and strain (tool_wear x torque).
Split — 60/20/20, stratified on the target (train 6000/203 pos,val 2000/68, test 2000/68).
Model comparison (validation ROC-AUC / PR-AUC):
Model	ROC-AUC	PR-AUC
Logistic Regression	0.921	0.435
Decision Tree	0.909	0.772
Random Forest	0.967	0.843
LightGBM	0.968	0.840
XGBoost	0.976	0.828
Tuning — RandomizedSearchCV (40 iterations, 5-fold, average_precision)on XGBoost and Random Forest. Tuned XGBoost (PR-AUC 0.831) did not beat thebaseline Random Forest (0.843), so by the pre-declared selection rule thetuned Random Forest was chosen.
Threshold — the recall >= 0.85 target is reachable only at t <= 0.05,where precision drops to ~0.37 (~100 false alarms per 2,000 machines);kept the F1-optimal threshold 0.40 instead.
Final model and results
Random Forest: n_estimators=500, max_features=0.5, min_samples_leaf=1, max_depth=None, max_samples=None, class_weight="balanced_subsample"(5-fold CV PR-AUC 0.900). Refit on train + validation, evaluated on theheld-out test set at threshold 0.40:

Metric	Value
ROC-AUC	0.985
PR-AUC	0.885
Recall (failures)	0.809
Precision (failures)	0.965
F1	0.880
                predicted OK   predicted FAILactual OK           1930              2actual FAIL           13             55
Only 2 false alarms out of 1,932 actual-OK cases, and 55 of 68 realfailures caught. Missed failures are mostly TWF (tool wear) events -9 of 13 - whose failure time is randomly distributed (200-240 min wear)in this dataset. With only 68 test failures, the 95% confidence intervalfor recall is roughly 0.70-0.89. Engineered features carry ~37% of totalimportance (power_kw 0.18, strain 0.11, temp_diff 0.08), alongsiderotational speed (0.23), torque (0.19) and tool wear (0.15).

Running the project
Python 3.14. train.py and the service need only [packages];notebook dependencies live in [dev-packages].

# environmentpip install pipenvpipenv install --dev# retrain (writes model.bin)pipenv run python train.py# serve locallypipenv run uvicorn predict:app --host 0.0.0.0 --port 9696
Docker
docker build -t capstone-pm:latest .docker run -it --rm -p 9696:9696 capstone-pm:latest
Smoke test (with the container or local server running)
pipenv run python smoke_test.py
Example request
curl -X POST http://localhost:9696/predict \  -H "Content-Type: application/json" \  -d '{"type": "L", "air_temperature": 299.0, "process_temperature": 309.0,       "rotational_speed": 1350, "torque": 52.0, "tool_wear": 220}'# {"failure_probability":0.836,"failure_prediction":1,"model_version":"1.0.0"}
Repository structure
├── data/ai4i2020.csv     # dataset (UCI AI4I 2020)├── notebook.ipynb        # EDA, model selection, tuning, evaluation├── train.py              # trains the final model, saves model.bin├── predict.py            # FastAPI service (/health, /predict)├── smoke_test.py         # end-to-end test of the running service├── model.bin             # trained pipeline + threshold (v1.0.0)├── Dockerfile├── Pipfile / Pipfile.lock└── README.md