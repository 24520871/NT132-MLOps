# MLOps Platform — NT132 Group 4

University MLOps project. Source proposal: `D:\abcdefgh\NT\NT132\Proposal_Group4_NT132.docx` (Vietnamese).
Goal: end-to-end MLOps platform on AWS — data versioning, automated training/eval, model registry with promote/rollback, FastAPI serving, monitoring + drift detection, automated retraining. Use cases: Fraud Detection, Customer Churn, Recommendation, Demand Forecasting.

**At the start of every session, read `docs/BUILD_PLAN.md`** — it has the stage-by-stage build plan, decisions, working rules and open items. Update its checkboxes as work completes.

High-level plan: `C:\Users\pc\.claude\plans\d-abcdefgh-nt-nt132-proposal-group4-nt1-inherited-fox.md`

## Current scope: MVP only
Train churn models on a real public dataset (IBM Telco Customer Churn, `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`; fail loudly if missing, never fall back to synthetic), track in MLflow, quality-gate, promote via aliases, serve with FastAPI. Run locally, no Docker/Airflow/AWS yet. Do not build later layers until the MVP is approved and working.

UI decision: no extra UI framework (no Streamlit). Use FastAPI Swagger at `/docs` for predictions and the MLflow UI for runs/registry.

Full-project skeleton exists as stub files (docstring/comment only, each TODO names its stage). Layout:
- `src/mlops/{data,training,registry,serving,monitoring}/` shared platform logic (package is `mlops`, NOT `platform`, which shadows a stdlib module)
- `usecases/{churn,fraud,recsys,forecast}/` per-use-case schema/features/model/config (churn also has data.py, train.py)
- `airflow/dags/`, `docker/{airflow,serving,mlflow}/`, `docker-compose*.yml`, `infra/{terraform,prometheus,grafana}/`, `.github/workflows/`, `tests/{unit,integration}/`, `docs/`, `notebooks/`, `dvc.yaml`, `Makefile`, `pyproject.toml`, `.env.example`
Stages (stop for user OK after each; details in `docs/BUILD_PLAN.md`): A data -> B train/MLflow -> C gate/promote -> D FastAPI+tests [M1 local MVP] -> E Docker Compose -> F deploy MVP on AWS [M2] -> G Airflow -> H monitoring -> I auto-retrain+rollback [M3] -> J CI/CD -> K other use cases -> L final report [M4]. Stub "Stage X" labels use this lettering.

## Stack (full project)
Python, scikit-learn/XGBoost, MLflow, DVC, Airflow, FastAPI, Docker, GitHub Actions (+Trivy), Prometheus/Grafana, Evidently, PostgreSQL, AWS EC2/S3/ECR.

## Decisions
- One platform, many use cases: each in `usecases/<name>/` with the same interface (load data, features, train, evaluate); later DAGs/API are parameterized by use-case name.
- MLflow **aliases** (`candidate`, `staging`, `production`, + `previous_production`), not deprecated stages. Rollback = repoint `production` alias. Decided 2026-11-12: candidate -> (Gate 1) -> staging -> (Gate 2, automatic) -> production, with automatic rollback after promote. Only a plan so far: implemented in Stages G and I; M1 code still goes candidate -> production directly. Details in `docs/BUILD_PLAN.md`.
- Decided 2026-12-14: promotion to production is **manual** (`promote_dag` in Airflow, after Gate 1 + Gate 2 in `training_dag`); rollback stays automatic.
- MVP MLflow store: local SQLite (`sqlite:///mlflow.db`); Postgres + S3 later.
- Deploy target: `docker compose` on a single EC2 (>= t3.large), S3 for DVC/artifacts, ECR for images.
- Metrics: Precision, Recall, F1, AUC (prioritize recall/AUC for churn).
- Telco cleaning: `TotalCharges` is text with 11 blanks -> numeric, fill 0; drop `customerID`; `Churn` Yes/No -> 1/0; stratified 80/20 split, fixed seed.

## Commands (Windows, from project root; full list in README.md)
- Setup: `python -m venv .venv`, `.venv\Scripts\python -m pip install -r requirements.txt`, `.venv\Scripts\python -m pip install -e .`
- Train: `.venv\Scripts\python -m usecases.churn.train`; promote: `-m mlops.registry.promote churn`; serve: `-m uvicorn mlops.serving.app:app`; tests: `-m pytest tests -q`
- Set `MLFLOW_DISABLE_AGENT_HINT=1` to silence MLflow hint output.

## Rules
- Plan first; don't write code until the user approves.
- Ask before downloading anything (Kaggle needs a login; user supplies the CSV).
- Never commit `.venv/`, `mlflow.db`, `mlruns/`. Under `data/` only redistributable public datasets are committed (decided 2026-12-04: Telco, `creditcard.csv.gz`, `movielens/`); Kaggle competition data (`store_item_demand_train.csv`) stays out because the repo is public.
- Don't present synthetic-data metrics as real results.
- Environment: Windows 11, Python 3.14, PowerShell. Git repo on GitHub (`24520871/NT132-MLOps`); work on feature branches and merge via PR; commit/push only when the user says so.

## Status
- [x] Scaffold: stub files for all stages, requirements, .gitignore, venv
- [x] A data, B train/MLflow, C gate/promote, D FastAPI + README — **M1 local MVP done 2026-10-28, 43 tests pass** (details: `docs/BUILD_PLAN.md` progress log)
- State: real Telco CSV in `data/raw/` (DVC-tracked with `dvc init --no-scm`; the small public CSV is also committed to git); `mlflow.db` has `churn` v1 = `production`; run `pip install -e .` in `.venv` first
- Direction 2026-11-15: team goal is a working dashboard first. Order **E -> H**; F (AWS) and G (Airflow) deferred; staging/rollback stay in G/I. Split in `docs/TASKS_DASHBOARD.md`. Three people work in parallel on branches; only the stage owner edits shared files.
- [x] E Docker Compose done 2026-11-16 (postgres + mlflow server + api + on-demand trainer, Python 3.12 images; start with `docker compose up -d --build`, then `docker compose run --rm trainer`; needs `.env` copied from `.env.example`)
- [x] F AWS deploy (M2) done 2026-11-23: ECR images + S3 artifacts + EC2 (`docker-compose.prod.yml`, `docs/runbook.md`); monitoring overlay also ran on EC2 (runbook F8); open: rate panels not confirmed under load, drift panel empty, full teardown untested; stop the instance when idle (`aws ec2 stop-instances`)
- [ ] G Airflow, [x] H API monitoring + SciPy drift/replay, [ ] I retrain+rollback (M3)
- 2026-12-09 (branch `feat/observed-drift`): Airflow flows verified on local Docker (train, gate reject, rollback, drift -> retrain). Drift now triggers retraining only; rollback = 5xx / p95 / recall drop inside the 24 h window. `monitoring_dag` starts with `compute_drift` (`mlops.monitoring.observe_drift`, real prediction log). RAM measured ~5.6 GB peak with Airflow: t3.large is enough with 1 webserver worker + swap
- 2026-12-10: Airflow + monitoring loop verified on EC2 (`docker-compose.airflow.prod.yml`, runbook F9; images pushed to ECR by hand; stop the instance when idle). Next: CI/CD (J, branch `feat/stage-j-cicd`), then L
- Demo of the monitoring loop: `python -m scripts.demo_drift normal|shifted|recall_drop` (needs the monitoring overlay for the prediction log), then trigger `monitoring_dag`; keep `monitoring_dag` paused between demos
- [x] J CI/CD done 2026-12-10: CI green on GitHub; CD (OIDC role `mlops-github-actions`, SSM deploy, 4 images to ECR) ran once on EC2 (runbook "CI/CD (Stage J)"). CD runs after every green CI on `main`; with the instance stopped it only pushes images
- [ ] L report (M4)
- [x] K other use cases (2026-12-01, branch `feat/stage-k-usecases`): fraud, forecast, recsys trained on real data and bootstrapped to production locally. Datasets/models/results in `docs/USECASES.md`. New use case = files in `usecases/<name>/` only (incl. `serving.py`); serve several with env `SERVE_USECASES`; first production model via `promote <name> --stage bootstrap`
