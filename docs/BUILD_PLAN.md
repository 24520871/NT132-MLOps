# Build Plan — NT132 MLOps Platform (Group 4)

Read this file and `CLAUDE.md` at the start of every session. Update the status checkboxes here as work completes.
Roadmap: **A–D local MVP -> E–F containerized MVP deployed on AWS -> G–I Airflow/monitoring/auto-retrain -> J–L CI/CD, other use cases, final report.** Current target: Stage A. (Stub files' "Stage X" TODO labels follow this lettering.)

## Working rules (every stage)
1. Do one stage at a time. After finishing, run the stage's tests/commands, report real results (never claim success unrun), update the checkboxes below and `CLAUDE.md` status, then **stop and wait for the user's OK**.
2. Ask before: downloading anything, deleting `mlflow.db` or other existing files, `git init`, installing heavy new tooling.
3. No secrets in files; config via env vars + `config.yaml`. Never commit `.venv/`, `mlflow.db`, `mlruns/`, `.env`; under `data/` only redistributable public datasets (see `.gitignore`, `data/raw/README.txt`).
4. Match the stub layout. Package is `mlops` (not `platform`). Keep code small; no abstractions beyond the use-case interface (schema / load+clean / features / model / train / evaluate).

## Decisions (change only if the user says so)
- Dataset: IBM Telco Customer Churn CSV at `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` (7,043 rows, 21 cols, 26.5% churn). Missing file -> raise a clear error; **never** fall back to synthetic data.
- Models: logistic regression baseline + XGBoost, as sklearn Pipelines (preprocessing inside the saved model).
- Metrics: ROC-AUC, precision, recall, F1 (+ confusion matrix artifact). Prioritize recall/AUC.
- Gate defaults (`usecases/churn/config.yaml`): `min_auc: 0.80`, `min_recall: 0.60`, and the candidate must not be worse than the current production model on AUC. (User to confirm.)
- MLflow: local SQLite `sqlite:///mlflow.db`; registry aliases `candidate` -> `staging` -> `production` (+ `previous_production` for rollback). No MLflow stages.
- Promotion lifecycle (decided 2026-11-12, implemented in Stages G and I, NOT in the M1 code): `candidate` --Gate 1 (offline metrics, current gate)--> `staging` --Gate 2 (automatic staging check)--> `production`. No human approval step. M1 code still goes candidate -> production directly until Stage G.
- Gate 2 (automatic): require a production baseline; validate staged/production signatures and schema, load both models, and require finite valid predictions on the same held-out sample. Comparison and latency are informational only; no undocumented threshold is applied.
- Automatic rollback (Stage I): after each promote, watch for a window (default 24 h, or N replay slices). Roll back if any of: API error rate or p95 latency > 2x baseline (Prometheus); recall (or AUC) drops > 0.05 vs. the value at gate time (delayed ground truth via replay). **Changed 2026-12-09 (user decision): feature drift is no longer a rollback trigger** (the data changed, the previous model does not fix it, and a drift-triggered rollback blocked retraining for the whole window). Drift, or a recall drop after the window, triggers retraining. Action: `production` := `previous_production`, tag the bad version `rolled_back=true` + reason (and block auto re-promotion), alert (email/Slack), API reload. Safeguards: max one rollback per version, cooldown between rollbacks, no `previous_production` -> alert only. Manual rollback stays available: `python -m mlops.registry.rollback churn`.
- API reload: router polls the `production` alias version every 30-60 s and reloads on change, plus an internal `POST /admin/reload` called right after promote/rollback.
- UI: none extra. FastAPI Swagger `/docs` + MLflow UI.
- Packaging: `pyproject.toml` with `pip install -e .` so `mlops` and `usecases` import cleanly; pytest config there too.
- Python: local 3.14 for MVP; Docker later may use 3.11 (check version-specific pins then).

---

## Stage A — Data (real dataset, validation, cleaning)
Goal: a loader that returns a clean, validated Telco DataFrame or fails loudly.

Tasks
- [x] `pyproject.toml`: project metadata, setuptools packages (`mlops`, `usecases`), pytest config. Add `pytest`, `pyyaml`, `dvc` to `requirements.txt`; `pip install -e .`.
- [x] `src/mlops/config.py`: load `usecases/<name>/config.yaml` + env overrides (MLflow URI, data path).
- [x] `usecases/churn/schema.py`: expected 21 columns, dtypes, allowed categorical values, numeric ranges (tenure 0–72, charges >= 0).
- [x] `src/mlops/data/validation.py`: generic `validate(df, schema)` -> raises with a readable list of problems (missing columns, bad dtypes, unexpected categories, out-of-range, null rates).
- [x] `src/mlops/data/ingest.py`: resolve path, raise `FileNotFoundError` with instructions (Kaggle `blastchar/telco-customer-churn`) if missing.
- [x] `usecases/churn/data.py`: **rewrite** — remove the synthetic generator. `load_data()` = ingest -> clean (`TotalCharges` to numeric, blanks -> 0; drop `customerID`; `Churn` Yes/No -> 1/0) -> validate. Add `split()` = stratified 80/20, fixed seed (split happens before any fitting).
- [x] DVC (local only): `dvc init`, `dvc add data/raw/...csv` (needs `git init` approval first; otherwise `dvc init --no-scm`). Fill `dvc.yaml`/`.dvcignore`.
- [x] `tests/unit/test_validation.py`: small in-memory fixtures (not the real CSV) — good frame passes; missing column, bad category, negative charge, blank TotalCharges handling.
Done when: real CSV loads -> 7,043 rows, 20 feature cols + target, no nulls, `TotalCharges` numeric, churn rate ≈ 26.5%; tests pass; removing the CSV gives the clear error.

## Stage B — Train + MLflow
Goal: one command trains two models, logs everything, registers the best as `candidate`.

Tasks
- [x] `usecases/churn/features.py`: `ColumnTransformer` (numeric: impute+scale; categorical: one-hot, handle_unknown=ignore).
- [x] `usecases/churn/model.py`: logistic regression (`class_weight=balanced`) and XGBoost (`scale_pos_weight`) pipelines; params from `config.yaml`.
- [x] `src/mlops/training/evaluate.py`: precision/recall/F1/AUC + confusion matrix; threshold 0.5 default (configurable).
- [x] `src/mlops/training/runner.py`: generic loop — load, split, fit each model, evaluate, log params/metrics/artifacts/model (with input example + signature) to MLflow; pick best by AUC.
- [x] `usecases/churn/train.py`: **rewrite** thin entry: `python -m usecases.churn.train`; registers best model as `churn` and sets alias `candidate`.
- [x] Old synthetic `mlflow.db`/`mlruns` deleted (user chose option 1).
- [x] `Makefile` targets (setup, train, promote, serve, mlflow-ui, test); README has the PowerShell commands.
- [x] Tests: evaluate() on known arrays; train smoke test on a tiny fixture frame (temp MLflow URI).
Done when: MLflow UI shows two runs with metrics (expect AUC ≈ 0.83–0.85), best model registered with `candidate` alias; no leakage (fit only on train split); tests pass.

## Stage C — Quality gate + promotion
Goal: promotion is explicit and never silent.

Tasks
- [x] `src/mlops/training/quality_gate.py`: pure function `evaluate_gate(candidate_metrics, thresholds, production_metrics=None) -> Decision(accepted, reasons)`.
- [x] `src/mlops/registry/promote.py`: read candidate metrics from its MLflow run; run gate; if accepted set `previous_production` = old production, `production` = candidate; if rejected leave production untouched, set tag `gate=rejected` + reasons. CLI: `python -m mlops.registry.promote churn`.
- [x] Thresholds read from `config.yaml`.
- [x] `tests/unit/test_quality_gate.py`: passes, fails AUC, fails recall, worse than production, no production yet (first model allowed if thresholds met).
Done when: running promote with a good candidate sets `production`; with thresholds set impossibly high it rejects, logs the reason, and production alias is unchanged. (`rollback.py` stays a stub until Stage G.)

## Stage D — FastAPI serving + tests
Goal: predictions from the production model via API, with correct errors.

Tasks
- [x] `src/mlops/serving/schemas.py`: pydantic request (Telco features, `Literal` categories, ranges) and response (`prediction`, `probability`, `model_version`).
- [x] `src/mlops/serving/router.py`: lazily load `models:/churn@production`; cache; reload method.
- [x] `src/mlops/serving/app.py`: `POST /predict/churn`, `GET /health` (process up), `GET /ready` (production model loadable). No production model -> HTTP 503 with an actionable message ("train and promote first"). Invalid body -> 422.
- [x] `tests/integration/test_api.py` (FastAPI `TestClient`): valid request, invalid request (422), no-production (503), health/ready. Use a tiny model fixture + temp MLflow store.
- [x] Add `fastapi`, `uvicorn`, `httpx` to `requirements.txt`; Makefile `serve` target (`uvicorn mlops.serving.app:app`).
Done when: with a promoted model, `/docs` Swagger returns a probability for a sample customer; with no model, `/ready` and `/predict/churn` return 503; tests pass.

## MVP wrap-up
- [x] README.md: install, get dataset, train, promote, serve, predict (curl + Swagger), MLflow UI, troubleshooting, shutdown.
- [x] Full test run; record results and any gaps in `docs/runbook.md`.
- [x] Update `CLAUDE.md` status; list remaining work.

---

## Stage E — Containerize the MVP (local Docker Compose)
Goal: the MVP runs identically in containers on the laptop. Prereq: Docker Desktop installed (check `docker --version` first and report).

Tasks
- [x] `docker/serving/Dockerfile` (FastAPI, Python 3.12-slim, non-root user) and `docker/mlflow/Dockerfile` (MLflow server).
- [x] `docker-compose.yml`: `postgres` (MLflow backend store, healthcheck), `mlflow` (backend = Postgres, artifacts = shared volume for now), `api` (serving), one-off `trainer` service (`docker compose run --rm trainer`). Config via `.env` (`.env.example` committed, `.env` ignored; no hardcoded credentials).
- [x] Switch MLflow URI from SQLite to the containerized server via env var; retrain (old SQLite runs are not migrated).
- [x] Pin dependency versions (known-good set from the working local MVP) and verify they install on Python 3.12 (xgboost 3.4 needs >=3.12, so the images use 3.12, not 3.11).
- [x] Verify: `docker compose config` valid -> `up -d` -> healthchecks green -> train in container -> promote -> `curl /predict/churn` works -> `docker compose down`.
Done when: the full train -> promote -> predict flow works with only Docker commands.

## Stage F — Deploy the MVP on AWS  (milestone M2: "MVP running in the cloud")
Goal: the Stage E stack runs on one EC2 instance, with S3 for data/artifacts and ECR for images. Every paid or account-changing action needs the user's explicit approval; the user runs `aws configure` / enters credentials themselves — never ask for or handle keys in chat.

What I need from the user first
- AWS account (student credits?), chosen region, a billing budget alert set, a CLI profile or SSO configured, an EC2 key pair, their public IP for security-group rules.

Tasks
- [x] Write `docs/runbook.md` AWS section: exact CLI commands for each resource, plus teardown commands. Terraform (`infra/terraform/`) is optional later; do manual/CLI first so it is understood and debuggable.
- [x] S3 bucket (versioned, private): DVC remote (`data/`) + MLflow artifact root.
- [x] ECR repos (`mlops-api`, `mlops-mlflow`, `mlops-trainer`); build, tag, push images from the laptop.
- [x] IAM: instance role (S3 bucket access + ECR pull, least privilege) — no access keys on the instance.
- [x] EC2: t3.large (>= 8 GB RAM), Ubuntu LTS, Docker + compose plugin; security group: SSH only from the user's IP, API/MLflow ports only from the user's IP (or API public if user wants a public demo; MLflow/Airflow/Grafana never public).
- [x] `docker-compose.prod.yml`: ECR image refs, S3 artifact root, restart policies, env from instance (no secrets in repo).
- [x] `dvc remote add` S3 + `dvc push`; MLflow artifacts to S3.
- [x] Deploy, run training on the instance, promote, smoke-test `/ready` and `/predict/churn` from the laptop.
- [x] Cost controls: stop instance when idle (done 2026-11-23), billing alarm, documented teardown (**teardown commands written but NOT yet run/tested**).
Done when: a prediction request from the laptop to the EC2 API returns a probability from a model whose artifacts live in S3; teardown commands documented and tested.
Status 2026-11-23: deploy + smoke-test done (`/predict/churn` from the laptop returned probability 0.9033, model v1, artifacts in S3). The monitoring overlay (Prometheus/Grafana) also ran on EC2 (targets `api`/`node`/`prometheus` up; dashboard shows serving model v1); see runbook F8. Still open: rate panels (requests/s, p95 latency, predicted churn) not yet confirmed under sustained traffic, drift panel empty until the drift script runs on EC2, full teardown untested. Instance is left running until the owner stops it.

## Stage G — Airflow orchestration
Goal: training runs as an Airflow DAG instead of a manual command.
- [x] `docker/airflow/Dockerfile` (Airflow 2.10.5, LocalExecutor, own Postgres metadata DB) in `docker-compose.airflow.yml`. RAM measured: ~5.6 GB peak locally, ~4.7 GB on EC2, so the 8 GB instance + swap is enough (no t3.xlarge).
- [x] `airflow/dags/ingest_dag.py` (validate data) and `training_dag.py`: validate -> train/evaluate -> Gate 1 -> Gate 2 (model left on `staging`); `promote_dag` (manual, decided 2026-12-14) -> promote -> reload API; a gate rejection ends as "skipped". The ML code runs through BashOperator in a separate venv inside the Airflow image (`$MLOPS_PYTHON`), not a separate trainer container, which also avoids the dependency clash.
- [x] Staging lifecycle: `registry/promote.py` runs Gate 1 (`candidate -> staging`), Gate 2 checks, and guarded promotion (`staging -> production`); `training_dag` runs validation -> train -> Gate 1 -> Gate 2 -> promotion -> API reload. Gate 2 requires a production baseline and uses objective signature/load/prediction checks; comparison and latency are informational, so no extra thresholds are configured. Unit and integration tests cover the staged alias flow.
- [x] API auto-reload: router polls the `production` alias, plus `POST /admin/reload` (token-protected); integration tests cover `/admin/reload` (503 without model, 401 without token). Alias-change polling test not confirmed.
- [x] `tests/integration/test_dags.py` (DAG structure; runs in the CI `dags` job); real Airflow runs with registry changes verified in Docker on 2026-12-09 (Stage I) and on EC2 on 2026-12-10 (below).
- [x] Redeploy to EC2 and re-verify (2026-12-10): `docker-compose.airflow.prod.yml` (ECR image, S3 artifacts, 1 webserver worker) + runbook F9. On the instance (7.6 GB RAM, 4 GB swap added): 5-file stack up, 3 DAGs import clean, `training_dag` 6/6 green (churn v2 promoted, v1 `previous_production`, API reloaded, model files in S3). RAM used about 4.7 GB with the whole stack, swap untouched. The Airflow image and the rebuilt `mlops-api` image were pushed to ECR by hand (CI/CD not done yet).
- [x] Monitoring loop on EC2 (2026-12-10, `scripts/demo_drift` from the laptop, 600 customers per mode): `shifted` -> drift share 0.58 -> `monitoring_dag` triggered `training_dag` -> v3 served; `recall_drop` -> recall 0.0 vs gate 0.7647 -> automatic rollback v4 -> v3, API reloaded. (v4 came from an extra hourly retrain: the accepted limitation above.)

- [x] Manual approval (2026-12-14): `training_dag` ends after Gate 2; a person promotes with `promote_dag` (fails red if the gates did not accept the staging version or production moved). Drift retraining therefore leaves the new model on `staging`. Automatic rollback unchanged. Grafana gate table shows Gate 1, Gate 2 and aliases (a `staging` version with gate2 accepted = waiting for approval). DAG tests pass in Airflow 2.10.5.

- [x] E-mail notifications (2026-12-14, code + tests): `mlops.notify` (Gmail SMTP, App Password in `.env`: `NOTIFY_SMTP_USER`, `NOTIFY_SMTP_PASSWORD`, `NOTIFY_EMAIL_TO`; unset = log only, a send error never fails the caller). Sent on: Gate 1/2 rejection, model waiting for approval (Gate 2 accepted), promotion done/refused, automatic rollback, rollback needed but blocked (no `previous_production`), retraining triggered, any failed task (DAG `on_failure_callback`). Verified on EC2 2026-12-15 (runbook F11): test mail and the approval mail from `training_dag` arrived.

## Stage H — Monitoring
- [x] API metrics (`serving/metrics.py`): request rate, latency, errors; prediction logging (`prediction_log.py`).
- [x] Prometheus (+ node-exporter, cAdvisor) and Grafana with provisioned dashboards and an alert rule (`infra/prometheus`, `infra/grafana`). Done 2026-11-16 (`docker-compose.monitoring.yml` overlay; cAdvisor skipped, node-exporter also carries the drift textfile; no Alertmanager yet).
- [x] Drift report (`monitoring/drift.py`) using SciPy KS/chi-square tests; drift share and detected status exported as Prometheus metrics; HTML report saved under `reports/` (git-ignored). Evidently 0.7.23 fails to import with the project's pinned pandas 3.1.0, so no dependency changes were made.
- [x] Replay script (`scripts/replay_drift.py`) compares normal and artificially shifted synthetic features in memory; output is marked simulated.
- [x] Performance helper reads the existing prediction log and reports Recall/AUC only when valid ground-truth labels are present; otherwise metrics remain unavailable.
- [x] `make drift` and unit tests for drift, performance, metrics export and deterministic replay.
- [x] Verified normal vs shifted replay; shifted features set `data_drift_detected=1` in Prometheus.

## Stage I — Automated retraining + rollback
- [x] (code + unit tests; run end to end in Airflow 2026-12-09/10) `monitoring/trigger_retrain.py`: drift/performance decay above threshold -> trigger `training_dag` -> gate vs. production -> promote or reject.
- [x] (code + unit tests) `registry/rollback.py`: repoint `production` to `previous_production`, tag the bad version `rolled_back=true` + reason, block its auto re-promotion, call `/admin/reload`. Manual CLI plus callable from the DAG.
- [x] (code + unit tests; run in Airflow/Docker 2026-12-09) Automatic rollback: `promote` tags `promoted_at`; `monitoring/auto_rollback.py` decides inside the watch window (`rollback.window_hours`, default 24 h) on 5xx rate / p95 latency > ratio x fixed baseline, recall drop vs. gate-time (drift share removed 2026-12-09, see Decisions); `monitoring_dag` runs `compute_drift`, then `check_rollback`, then reload API, or alert (task fails) when blocked (no `previous_production`, cooldown, already rolled back). Simulated metrics never trigger it. Thresholds in `config.yaml` are proposals; no Slack/email alert yet (failed Airflow task only).
- [x] Tests: rollback restores the previous version; blocked re-promotion; no-previous case; cooldown.
- [x] Observed drift (2026-12-09): `monitoring/observe_drift.py` compares the training split with the last `monitoring.drift_window_rows` requests in the API's prediction log (`simulated=0`), first task (`compute_drift`) of `monitoring_dag`; too few requests removes the metric (unknown, not "no drift"). Airflow mounts `./reports`.
- [x] Verified in Airflow on Docker (2026-12-09, churn): full `training_dag` (6/6), Gate 1 rejection (`min_auc 0.999` -> skipped, production unchanged), `monitoring_dag` no-signal path, rollback blocked -> task fails, drift -> `training_dag` triggered -> new version promoted and served. Drift came from 300 real held-out customers deliberately shifted on 10/19 features and sent through the API (demo traffic, not natural drift).
- [x] Delayed ground truth (2026-12-09): predictions accept an optional `X-Request-ID`; `POST /feedback/<usecase>` stores the real outcome in `ground_truth.jsonl`; `observe_drift` joins them on request_id and exports `model_recall`/`model_auc` for the newest served version over the last `performance_window_rows` (1500; 500 rows gave a 0.057 recall swing on normal traffic, above the 0.05 rollback threshold).
- [x] Demo traffic `scripts/demo_drift.py` (`normal` / `shifted` / `recall_drop`, real held-out customers + their real labels, inputs changed on purpose). Verified in Airflow on Docker 2026-12-09: normal -> recall 0.7647 = gate value, nothing happens; recall_drop -> recall 0.048 -> rollback v8 -> v7; shifted -> drift 0.53 -> retrain -> new version served. Demo order: shifted before recall_drop (one retrain per production version and condition).
- [x] Aliases: a Gate 1 rejection removes `candidate`; a promotion removes `staging` (a Gate 2 rejection keeps it for `--stage bootstrap`).
- Known limitation (accepted, academic scope): while drift persists, each hourly `monitoring_dag` run retrains once more (every retrain is a new version, so the per-version dedupe does not stop it). Keep `monitoring_dag` paused outside demos.
- [x] Delayed ground truth and demo: `scripts/demo_drift.py` sends held-out customers, then their real labels through `/feedback`; drift -> retrain -> promote -> serve and the rollback were both shown in Airflow on Docker (2026-12-09) and on EC2 (2026-12-10). `scripts/demo_auto_rollback` (time-sliced replay on a temp registry) remains as an offline rollback demo.

## Stage J — CI/CD
Done 2026-12-10: CI green on GitHub, first CD run deployed to EC2 (runbook "CI/CD (Stage J)").
- [x] `.github/workflows/ci.yml`: `lint` (ruff, rules pinned in `pyproject.toml`), `test` (pytest, Python 3.12), `dags` (Airflow 2.10.5 DagBag import + `test_dags.py`), `compose` (all compose stacks validate), `images` (docker build api/mlflow/airflow + Trivy, fail on HIGH/CRITICAL with a fix; exceptions in `.trivyignore`).
- [x] `.github/workflows/cd.yml`: after CI succeeds on `main` (or manual): build + push `mlops-api`/`mlops-trainer`/`mlops-mlflow` to ECR (SHA + `latest`), deploy to EC2 through SSM Run Command, GitHub OIDC -> IAM role (no keys, no SSH). Off until repo variable `CD_ENABLED=true`. Role policies: `infra/github-oidc/`.
- [x] Owner steps (J1/J2 in the runbook): OIDC provider + role (token subject uses GitHub's immutable ids), `AmazonSSMManagedInstanceCore` on `mlops-ec2-role`, GitHub environment `production` with its variables, `CD_ENABLED` as a repository variable (the job-level `if` cannot see environment variables). Branch protection not set (optional).
- [x] First CI run green after fixes (PR #17; airflow image Trivy is report-only, mlflow FileStore CVE accepted in `.trivyignore`); first CD run (manual) pushed four images and redeployed the 5-file stack on EC2 through SSM.

## Stage K — Remaining use cases
Datasets, models and real results: `docs/USECASES.md`.
- [x] Fraud: ULB credit-card fraud (OpenML 1597 = Kaggle mlg-ulb, `data/raw/creditcard.csv`); logreg vs XGBoost, selected by PR-AUC; trained on real data, `fraud` v1 bootstrapped to production locally.
- [x] Forecast: Kaggle Store Item Demand (`data/raw/store_item_demand_train.csv`, supplied by the user); log-target Ridge vs XGBoost, last 90 days held out; trained on real data (Ridge RMSE 7.5607, MAE 5.8445, sMAPE 12.30 %), `forecast` v1 bootstrapped to production locally.
- [x] Recsys: MovieLens ml-latest-small (`data/raw/movielens/`); popularity vs PureSVD, precision@10; trained on real data, `recsys` v1 bootstrapped to production locally.
- [x] Abstraction fixes: task-based evaluation + configurable selection metric; generic Gate 1 rules (`min_/max_<metric>`, `*_drop/_rise_vs_production`); Gate 2, data check and API load the use case by name; per-use-case `serving.py` adapters and `SERVE_USECASES`; `promote --stage bootstrap` for a use case's first production model.
- [x] Grafana for all four (2026-12-14): adapters return an `Observation` from `summarize(resp)`; the API exports `predictions_total{usecase,label}`, `prediction_probability{usecase}` (classifiers) and `prediction_value{usecase}` (forecast). Dashboard "MLOps - overview" has a use-case selector: API row (rate, 5xx, latency, model version), predictions row (outcome mix, probability or forecast distribution, gate results), and a churn-only model-quality row. Previewed locally with real traffic on all four endpoints. On EC2 (2026-12-14, runbook F10): fraud, recsys, forecast trained by `training_dag` and bootstrapped, all four served, per-use-case metrics in Prometheus.
- [ ] Still churn-only (accepted): prediction log, drift, recall/AUC, rollback and retrain trigger (Stage H/I scope). Gate thresholds of the new use cases confirmed as they are (2026-12-14).

## Stage L — Final evaluation and report
- [x] `docs/architecture.md`: components, model lifecycle, use cases (2026-12-14).
- [ ] (not needed: no written report) End-to-end demo script, API load test (latency), finalize, `docs/runbook.md`, report/slides material. Tear down or stop AWS resources.

## Milestones
| Milestone | Stages | Result |
|---|---|---|
| M1 Local MVP | A–D | Telco churn trained, gated, promoted, served locally |
| M2 Cloud MVP | E–F | Same MVP in Docker on AWS (EC2 + S3 + ECR) |
| M3 Automation | G–I | Airflow pipeline, monitoring/drift, auto-retrain, rollback |
| M4 Complete | J–L | CI/CD, all four use cases, final demo and report |

## Open items needing the user
- [x] Telco CSV placed in `data/raw/`
- [x] Gate thresholds confirmed 2026-12-14, kept as they are (AUC >= 0.80, recall >= 0.60; rollback: recall drop 0.05, latency 2x, 24 h window; other use cases: values in their `config.yaml`)
- [x] Decided 2026-11-15 (dashboard-first, no AWS yet): **order E -> H**, with **F deferred** (not dropped) and **G deferred** until after the dashboard works. Staging/Gate 2/rollback stay in G and I (not pulled forward). Drift runs as a script until Airflow exists. Task split for 3 people: `docs/TASKS_DASHBOARD.md`. Stage H tasks may start in parallel with E on code that needs no Docker (metrics, drift, replay); running Prometheus/Grafana needs E first.
- [x] Decided 2026-11-12: add `staging` alias + Gate 2, automatic rollback, automatic checks only (plan/diagram updated; code in Stages G and I)
- [x] Old synthetic `mlflow.db` deleted

## Progress log
- **M1 local MVP (Stages A–D) completed 2026-10-28**, run unattended at the user's request. At that time 43 tests passed. Real Telco data: 7,043 rows, churn 26.5 %. Results on the 20 % test split: logreg AUC 0.8415 / recall 0.7834; XGBoost AUC 0.8398 / recall 0.7754. Best (logreg) registered as `churn` v1 and promoted to `production` (gate defaults AUC>=0.80, recall>=0.60 — chosen by Claude, user has not confirmed).
- **Stage H Drift/Replay implementation completed 2026-11-17:** 77 project tests pass. Uses SciPy because Evidently 0.7.23 imports an API removed from the project's pandas 3.1.0; Replay metrics are labeled simulated. Performance metrics are omitted unless the prediction log contains valid ground truth.
- **Stage K implemented 2026-12-01** on `feat/stage-k-usecases`: fraud (real data: XGBoost PR-AUC 0.8807, recall 0.8367, precision 0.8723) and recsys (real data: PureSVD precision@10 0.1992 vs popularity 0.1255) trained and bootstrapped to production in the local store; forecast trained on the user-supplied Kaggle CSV (Ridge RMSE 7.5607, MAE 5.8445, sMAPE 12.30 %) and bootstrapped too. First production version of a new use case uses `--stage bootstrap` (Gate 2 needs a baseline). Local note: churn v1 in this machine's `mlflow.db` points to artifacts under an old OneDrive path and cannot be loaded until churn is retrained.
- Deviations / notes: MLflow 3.17's default skops serialization rejected our pipelines (untrusted numpy types), so models are logged with `cloudpickle` (acceptable for our own trusted store; revisit if models ever come from untrusted sources). DVC works without git (`dvc init --no-scm`). Next up: Stage E (Docker Compose) — needs Docker Desktop check first; waiting for the user's OK.
- **Check 2026-12-07 on `main` (f573fed):** full test run 167 passed, 2 skipped (268 s). Stages G/I code is merged and unit-tested, but the Airflow stack, post-promote watch window and demo script have not been run end to end; G Dockerfile/compose and EC2 redeploy still open.
