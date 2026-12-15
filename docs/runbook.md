# Runbook

## M1 local MVP — verification record (2026-10-28)
Everything below was actually run on the developer machine (Windows 11, Python 3.14.3; mlflow 3.17.2,
scikit-learn 1.9.1, xgboost 3.4.1, fastapi 0.162.0, pandas 3.1.0).

- **Tests:** `pytest tests` -> 43 passed (data validation/cleaning, evaluation, quality gate, training + promotion
  against an isolated MLflow store, API contract incl. 422/503 and hot-reload of a new production version).
- **Real data:** 7,043 rows, 19 features + target, 0 nulls after cleaning, churn rate 26.54 %; 80/20 stratified split.
- **Training results (test split, threshold 0.5):**

| Model | AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| logreg (selected) | 0.8415 | 0.5043 | 0.7834 | 0.6136 |
| xgboost | 0.8398 | 0.5169 | 0.7754 | 0.6203 |

- **Registry:** `churn` v1, gate `accepted` (thresholds AUC >= 0.80, recall >= 0.60), alias `production`.
- **Live API check:** uvicorn on port 8000 — `/ready` 200 (v1); high-risk sample -> churn p=0.90; low-risk sample ->
  no_churn p=0.015; `{"tenure": -1}` -> 422; `/docs` 200. Server stopped afterwards.
- **Not verified:** MLflow UI was not launched (only the registry/runs were queried through the client API).
  No Docker, Airflow, AWS or git yet.

## AWS (Stage F) — deploy the MVP on one EC2 instance
Region `ap-southeast-2`. Stack: `docker-compose.yml` + `docker-compose.prod.yml` (images from ECR, MLflow artifacts in S3).
Monitoring (Prometheus/Grafana) is added only after the smoke test below passes. Never put AWS keys in `.env`:
the containers use the EC2 instance role. Commands marked (laptop) run in PowerShell, (ec2) in the SSH session.
Status: written, **not yet run end to end**.

Prerequisites already created (steps 1-9 of the preparation): budget alert, S3 bucket (private, versioned),
3 ECR repos (`mlops-api`, `mlops-mlflow`, `mlops-trainer`), role `mlops-ec2-role` + instance profile,
key pair `mlops-key`, security group `mlops-sg` (22 and 8000 from the owner's IP only), EC2 t3.large with Docker.

### F1. Let containers reach the instance role (ec2 metadata hop limit) (laptop)
Containers are one network hop behind the instance. With the default hop limit of 1 they cannot read the role
credentials, and boto3 fails with `NoCredentialsError` when writing to S3.
```powershell
aws ec2 modify-instance-metadata-options --instance-id <INSTANCE_ID> --http-put-response-hop-limit 2 --http-tokens required --region ap-southeast-2
```

### F2. Build and push images (laptop, repo root, Docker Desktop running)
Copy `.env.example` to `.env` first and fill `POSTGRES_*`, `ECR_REGISTRY`, `AWS_REGION`, `S3_BUCKET` (uncomment the last three).
```powershell
$env:DOCKER_DEFAULT_PLATFORM = "linux/amd64"   # belt and braces; docker-compose.prod.yml also pins platform: linux/amd64
# After pushing, verify: docker image inspect <ECR>/mlops-api:latest --format "{{.Os}}/{{.Architecture}}"  -> linux/amd64
aws ecr get-login-password --region ap-southeast-2 | docker login --username AWS --password-stdin <ACCOUNT>.dkr.ecr.ap-southeast-2.amazonaws.com
docker compose -f docker-compose.yml -f docker-compose.prod.yml build
docker compose -f docker-compose.yml -f docker-compose.prod.yml --profile train build trainer
docker compose -f docker-compose.yml -f docker-compose.prod.yml --profile train push
```
Check in the ECR console that all three repos have a `latest` image.

### F3. DVC remote on S3 (laptop, venv active; needs the `dvc-s3` extra)
```powershell
.venv\Scripts\python -m pip install "dvc[s3]"
.venv\Scripts\dvc remote add -d s3remote s3://<BUCKET>/dvc
.venv\Scripts\dvc push
```
Commit the resulting `.dvc/config` change. The small public CSV is also in git, so the instance does not need `dvc pull` for the first run.

### F4. Start the stack (ec2)
```bash
git clone https://github.com/24520871/NT132-MLOps.git && cd NT132-MLOps
git checkout feat/aws-deploy            # or main once the PR is merged
cp .env.example .env && nano .env       # set POSTGRES_PASSWORD (your own), uncomment/fill ECR_REGISTRY, AWS_REGION, S3_BUCKET
aws ecr get-login-password --region ap-southeast-2 | docker login --username AWS --password-stdin <ACCOUNT>.dkr.ecr.ap-southeast-2.amazonaws.com
docker compose -f docker-compose.yml -f docker-compose.prod.yml pull
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --no-build
docker compose -f docker-compose.yml -f docker-compose.prod.yml ps
```
Expected: postgres healthy, mlflow and api running (the api may report not ready until a model is promoted).

### F5. Train and promote on the instance (ec2)
```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml --profile train run --rm trainer
```
Check S3 has objects under `mlflow-artifacts/` (console or `aws s3 ls s3://<BUCKET>/mlflow-artifacts/ --recursive | head`).
The registry is a fresh Postgres DB, so `churn` v1 is created here; the laptop's `mlflow.db` is not carried over.

### F6. Smoke test (laptop)
```powershell
curl http://<EC2_PUBLIC_IP>:8000/ready
```
Then open `http://<EC2_PUBLIC_IP>:8000/docs` and call `POST /predict/churn` with the sample payload in `docs/DEVELOPMENT.md` ("Predict (PowerShell)", replace `127.0.0.1` with the instance IP). Expected: a churn probability.
MLflow UI through a tunnel (port 5000 is bound to localhost on the instance only):
```powershell
ssh -i $HOME\.ssh\mlops-key.pem -L 5000:localhost:5000 ubuntu@<EC2_PUBLIC_IP>
```
then browse `http://localhost:5000`.

### F7. Cost control and teardown
Stop when idle (disk and any Elastic IP are still billed; the public IP changes on the next start, so update the `8000` security-group rule only if *your* IP changed):
```powershell
aws ec2 stop-instances --instance-ids <INSTANCE_ID> --region ap-southeast-2
aws ec2 start-instances --instance-ids <INSTANCE_ID> --region ap-southeast-2
```
Full teardown (irreversible; empties the bucket and deletes images and the instance):
```powershell
aws ec2 terminate-instances --instance-ids <INSTANCE_ID> --region ap-southeast-2
aws ecr delete-repository --repository-name mlops-api --force --region ap-southeast-2
aws ecr delete-repository --repository-name mlops-mlflow --force --region ap-southeast-2
aws ecr delete-repository --repository-name mlops-trainer --force --region ap-southeast-2
aws s3 rb s3://<BUCKET> --force     # versioned bucket: also delete old versions in the console, or use a lifecycle rule
aws ec2 delete-security-group --group-id <SG_ID> --region ap-southeast-2   # after the instance is gone
aws ec2 delete-key-pair --key-name mlops-key --region ap-southeast-2
aws iam remove-role-from-instance-profile --instance-profile-name mlops-ec2-profile --role-name mlops-ec2-role
aws iam delete-instance-profile --instance-profile-name mlops-ec2-profile
aws iam delete-role-policy --role-name mlops-ec2-role --policy-name s3-access
aws iam detach-role-policy --role-name mlops-ec2-role --policy-arn arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly
aws iam delete-role --role-name mlops-ec2-role
```
Teardown has not been tested yet; run it once after the smoke test and record the result here.

### F8. Monitoring on EC2 (Prometheus + Grafana overlay)
Run after F6 passes. Ports 3000/9090 are bound to `127.0.0.1` on the instance and are not in the security group:
reach them through an SSH tunnel only.
1. (laptop) Start the instance and read its new public IP (it changes on every start):
```powershell
aws ec2 start-instances --instance-ids i-045ce62867ca51c51 --region ap-southeast-2
aws ec2 wait instance-running --instance-ids i-045ce62867ca51c51 --region ap-southeast-2
aws ec2 describe-instances --instance-ids i-045ce62867ca51c51 --region ap-southeast-2 --query "Reservations[].Instances[].PublicIpAddress" --output text
```
If SSH times out, the home IP changed and the security group blocks it: add the new IP as `/32` for ports 22 and 8000
(`aws ec2 authorize-security-group-ingress --group-name mlops-sg --protocol tcp --port 22 --cidr <IP>/32 --region ap-southeast-2`).
Keeping both usual home IPs as two `/32` rules is fine; never open 22 to `0.0.0.0/0`.
2. (ec2) Get the latest code (history of the branch was rewritten once, so reset instead of pull):
```bash
cd ~/NT132-MLOps && git fetch origin && git reset --hard origin/feat/aws-deploy
```
3. (ec2) Add `GRAFANA_ADMIN_PASSWORD=<your own password>` to `.env` (never commit or paste it), then create the log folders:
```bash
mkdir -p reports/prediction_log reports/metrics && chmod -R 777 reports
```
Without write access the API silently fails to write the prediction log and those panels stay empty.
4. (ec2) ECR login (tokens last ~12 h), then start all three files:
```bash
aws ecr get-login-password --region ap-southeast-2 | docker login --username AWS --password-stdin 454328770846.dkr.ecr.ap-southeast-2.amazonaws.com
docker compose -f docker-compose.yml -f docker-compose.prod.yml -f docker-compose.monitoring.yml up -d --no-build
docker compose -f docker-compose.yml -f docker-compose.prod.yml -f docker-compose.monitoring.yml ps
```
5. (laptop) Tunnel and browse `http://localhost:3000` (dashboard "MLOps - overview", pick the use case at the top) and `http://localhost:9090/targets`:
```powershell
ssh -i $HOME\.ssh\mlops-key.pem -L 3000:localhost:3000 -L 9090:localhost:9090 ubuntu@<EC2_PUBLIC_IP>
```
6. (laptop) Generate traffic so the rate panels show data (about 90 s, using `$body` from `docs/DEVELOPMENT.md`):
```powershell
1..90 | ForEach-Object { Invoke-RestMethod -Method Post -Uri http://<EC2_PUBLIC_IP>:8000/predict/churn -ContentType application/json -Body $body | Out-Null; Start-Sleep -Seconds 1 }
```
Verification record (2026-11-23): Prometheus targets `api`, `node`, `prometheus` all `up = 1`; Grafana showed "Serving model v1" and the
predicted-probability histogram after 9 successful predictions (probability 0.9033, model v1). **Not yet confirmed:** the request-rate,
p95-latency and predicted-churn panels under sustained traffic. "Data drift: no data" is expected until the drift/replay script has run.

### F9. Airflow + monitoring DAG on EC2 (Stage G)
Adds Airflow (image from ECR, artifacts in S3) to the F8 stack through `docker-compose.airflow.prod.yml`. Status: **run on EC2 on 2026-12-10**
(steps 1-6 below worked as written: `training_dag` 6/6, drift -> retrain, recall drop -> rollback; `demo_drift` took ~5 min per 600 customers over the Internet).
Memory: the whole stack used about 4.7 GB of the instance's 7.6 GB with one webserver worker (set in the file) and 4 GB swap (never touched).
Move to a bigger instance only if containers get OOM-killed.
1. (laptop) One more ECR repo, then build and push the Airflow image with the same files as F2 (add `-f` for the three Airflow files):
```powershell
aws ecr create-repository --repository-name mlops-airflow --region ap-southeast-2
$F = "-f docker-compose.yml -f docker-compose.prod.yml -f docker-compose.monitoring.yml -f docker-compose.airflow.yml -f docker-compose.airflow.prod.yml".Split(' ')
aws ecr get-login-password --region ap-southeast-2 | docker login --username AWS --password-stdin 454328770846.dkr.ecr.ap-southeast-2.amazonaws.com
docker compose @F build api airflow-scheduler
docker compose @F push api airflow-scheduler
```
   The F2 `mlops-api` image must be rebuilt too: it now has `POST /feedback` and the `X-Request-ID` header the demo script uses.
2. (ec2) Swap, latest code, `.env`, folders:
```bash
sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
cd ~/NT132-MLOps && git fetch origin && git checkout main && git reset --hard origin/main
nano .env     # add AIRFLOW_DB_PASSWORD, AIRFLOW_ADMIN_PASSWORD, AIRFLOW_SECRET_KEY (your own values; never paste them in chat)
mkdir -p reports/prediction_log reports/metrics reports/drift && chmod -R 777 reports
```
3. (ec2) Start all five files (pull first; the scheduler depends on `prometheus`, hence the monitoring overlay):
```bash
F="-f docker-compose.yml -f docker-compose.prod.yml -f docker-compose.monitoring.yml -f docker-compose.airflow.yml -f docker-compose.airflow.prod.yml"
aws ecr get-login-password --region ap-southeast-2 | docker login --username AWS --password-stdin 454328770846.dkr.ecr.ap-southeast-2.amazonaws.com
docker compose $F pull && docker compose $F up -d --no-build && docker compose $F ps
docker compose $F exec -T airflow-scheduler airflow dags list-import-errors     # expect: No data found
docker stats --no-stream
```
4. (ec2) First production model if `/ready` is not ready (fresh registry), from inside the scheduler container:
```bash
docker compose $F exec -T airflow-scheduler bash -c '$MLOPS_PYTHON -m usecases.churn.train && $MLOPS_PYTHON -m mlops.registry.promote churn --stage gate1 && $MLOPS_PYTHON -m mlops.registry.promote churn --stage bootstrap'
```
5. (laptop) Tunnel to the Airflow UI (`:8080`, user `admin`), unpause and trigger `training_dag`; expect 4 green tasks and a new version on `staging`.
   Review it (MLflow tags, Grafana table "Quality gate and approval"), then trigger `promote_dag` with the same `{"usecase": ...}`
   to move it to `production` and reload the API (manual approval, decided 2026-12-14; until 2026-12-14 training promoted on its own):
```powershell
ssh -i $HOME\.ssh\mlops-key.pem -L 8080:localhost:8080 -L 3000:localhost:3000 ubuntu@<EC2_PUBLIC_IP>
```
6. (laptop) Demo of the monitoring loop against the instance (real held-out customers + labels, inputs changed on purpose). Run `shifted`
   first (retrain: the new model waits on `staging`; trigger `promote_dag` to serve it), `recall_drop` after (rollback, still automatic),
   triggering `monitoring_dag` in the UI after each; keep `monitoring_dag` paused between demos:
```powershell
.venv\Scripts\python -m scripts.demo_drift normal --api-url http://<EC2_PUBLIC_IP>:8000
.venv\Scripts\python -m scripts.demo_drift shifted --api-url http://<EC2_PUBLIC_IP>:8000
.venv\Scripts\python -m scripts.demo_drift recall_drop --api-url http://<EC2_PUBLIC_IP>:8000
```
   If `ADMIN_TOKEN` is set in the instance's `.env`, export the same value as `ADMIN_TOKEN` in the laptop shell first (the script sends it to `/feedback`).
7. Stop the instance when done (F7).

### F10. Serve fraud, forecast and recsys on EC2 (done 2026-12-14)
Code and images arrive through CD; models, data and `.env` do not. One time per use case (all through SSM or SSH on the instance):
1. Forecast only: the Kaggle file is not in git. Copy `data/raw/store_item_demand_train.csv` to the instance
   (2026-12-14: through a temporary object `s3://<bucket>/tmp/`, `aws s3 cp` on the instance, then the object was deleted).
2. `.env`: `SERVE_USECASES=churn,fraud,forecast,recsys`, then `up -d` with the five files (F9 step 3).
3. Trigger `training_dag` with `{"usecase": "<name>"}`. The first run ends at `gate2_check` = skipped (no production baseline), so promote
   the first model once from the scheduler container: `$MLOPS_PYTHON -m mlops.registry.promote <name> --stage bootstrap`, then `POST /admin/reload`.
   Later runs stop after Gate 2 with the new model on `staging`; promote it by hand with `promote_dag`.
4. Check `/ready/<name>`; Grafana "MLOps - overview": pick the use case at the top.

Result 2026-12-14: `training_dag` green for fraud (66 s), recsys (37 s), forecast (54 s); bootstrap v1 for each; churn stays v3.
Demo traffic sent inside the stack (1338 real held-out rows per endpoint, all 200): Prometheus had `predictions_total` per use case
(fraud 135 / legit 1203, cold_start 259 / known_user 1079, ...) and `model_version_info` for all four. RAM 4.6 GB of 7.6 GB, swap unused.
Note: a script sent through SSM as stdin is eaten by the first `docker compose exec`; write it to a file and run `bash file </dev/null`.

### F11. E-mail notifications
1. (browser, once) Sender Gmail (a separate project account is safer): turn on 2-step verification, create an App Password at
   https://myaccount.google.com/apppasswords.
2. Add to `.env` on the laptop and on the instance (never commit): `NOTIFY_SMTP_USER`, `NOTIFY_SMTP_PASSWORD`, `NOTIFY_EMAIL_TO`.
3. Recreate the Airflow containers so they see the new variables (`up -d` with the five files), then send a test mail:
   `docker compose $F exec airflow-scheduler bash -c '$MLOPS_PYTHON -m mlops.notify "test" "hello"'`.
Events: Gate 1/2 rejected, model waiting for approval, promoted / promotion refused, automatic rollback,
rollback needed but blocked, retraining triggered, any failed task. Revoke by deleting the App Password.
Result 2026-12-15 on EC2 (`70e9a9c`): the three `NOTIFY_*` lines were copied into the instance's `.env` with `scp`
(not through SSM, whose command history keeps parameters in plain text); test mail sent from the scheduler container;
`training_dag` for churn sent "churn v7 is waiting for approval" after Gate 2 (v7 left on `staging`, production v6).

## Airflow (Stage G) — local, docker compose overlay
Local run (Docker Desktop). On EC2 see F9 above. Setup details: section "Local Airflow (Stage G infrastructure)" below.
1. Add to `.env` (see `.env.example`): `AIRFLOW_DB_PASSWORD`, `AIRFLOW_ADMIN_PASSWORD`, `AIRFLOW_SECRET_KEY` (your own values).
2. Start all three files together (the scheduler depends on `prometheus`): `docker compose -f docker-compose.yml -f docker-compose.monitoring.yml -f docker-compose.airflow.yml up -d --build` (first build installs the ML stack into the image's `mlops-venv`, several minutes).
3. Open `http://localhost:8080` (user `admin`). DAGs are created paused: unpause `training_dag`, then "Trigger DAG" (optionally with config `{"usecase": "fraud"}`; default `churn`).
   CLI alternative: `docker exec nt132-mlops-airflow-scheduler-1 airflow dags trigger training_dag --conf '{"usecase": "fraud"}'`.
4. Expected run: `validate_data` -> `train_evaluate` -> `gate1_to_staging` -> `gate2_check`, all green; the new version is on `staging`. Then trigger `promote_dag` (same config) by hand: `promote_production` -> `reload_api`; in the MLflow UI the new version gets `production`, the old one `previous_production`. `promote_dag` fails (red) if Gate 1/2 did not accept that staging version or production changed since Gate 2. A gate rejection shows the gate task and the ones after it as *skipped* (not failed) and production stays untouched; the reasons are tags on the model version (`gate_reasons`, `gate2_reasons`) and in the task log.
5. `ingest_dag` (`@daily`) only validates the dataset.
Notes
- The DAG tasks call `$MLOPS_PYTHON` (separate venv in the Airflow image); the Airflow Python never imports scikit-learn/mlflow.
- Gate 2 needs a production baseline: a use case with no production model is rejected there. Bootstrap its first version once by hand (`python -m mlops.registry.promote <usecase> --stage gate1`, then `--stage bootstrap`).
- `reload_api` reloads every use case listed in `SERVE_USECASES` (default `churn` only).
- Task logs: Airflow UI, or the `airflowlogs` volume. Airflow's metadata is in its own `airflow-db` Postgres (volume `airflowdb`).
- Memory: Airflow adds about 2.5 GB (measured whole stack ~5.6 GB while training); the EC2 override is `docker-compose.airflow.prod.yml` (F9).
- Without Airflow the same flow still works: `docker compose --profile train run --rm trainer`.
- Containers created before the project folder moved keep bind mounts to the old path (Prometheus then cannot read its config, the webserver exits). Recreate them with the `up -d --build` command above.

Verification record (2026-12-07, code of `main`): stack rebuilt with the three files; webserver and scheduler healthy; `ingest_dag`, `training_dag`, `monitoring_dag` imported with no import errors. `training_dag` triggered with `{"usecase": "fraud"}`: all 6 tasks succeeded; fraud v2 (XGBoost, PR-AUC 0.8797) passed Gate 1 against production v1 and Gate 2, became `production`, v1 became `previous_production`; `reload_api` succeeded.

### Known pitfalls
- `docker login ... 400 Bad Request` on the laptop: Windows PowerShell 5.1 corrupts the password when `aws ecr get-login-password` is piped into `docker login`. Run that one line in Git Bash (or PowerShell 7); on the EC2 instance it works as written.
- SSH `Connection timed out`: home IP changed; see F8 step 1. An empty `$MYIP` gives `CIDR block /32 is malformed`.
- Compose files must be listed in order base, prod, monitoring (`-f ... -f ... -f ...`); `--no-build` because images come from ECR.
- `exec format error` in a container: image was built for ARM; rebuild with `DOCKER_DEFAULT_PLATFORM=linux/amd64`.
- `NoCredentialsError` / 403 on S3: hop limit not raised (F1), role missing S3 permissions, or wrong `S3_BUCKET`.
- API returns 503 on `/ready`: no model has the `production` alias yet (run F5), or the model was logged before the artifact root pointed at S3.
- `ports: !override` needs Docker Compose >= 2.24 (`docker compose version`).

## Data validation before training

The churn data check is the input gate that runs before any model training. It reads the configured CSV
(`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` by default; `DATA_PATH` can override it), verifies the
original CSV header, then uses the existing churn cleaner and schema. The expected raw file has the
`customerID`, 19 churn feature columns, and `Churn` target. At least 100 rows are required by the
existing schema. Feature nulls, invalid categories, numeric types/ranges, malformed nonblank
`TotalCharges`, invalid target labels, and a target missing either class are rejected. Blank
`TotalCharges` values retain the existing cleaning behavior and become `0.0`.

Run from the repository root:

```powershell
.venv\Scripts\python.exe -m mlops.data.check churn
```

The command prints a JSON result with `passed`, dataset filename, row/column counts, checks, and
failures. It exits `0` when the dataset passes and nonzero when it fails; it never substitutes
synthetic data. In Airflow, `training_dag.validate_data` invokes the same module through
`$MLOPS_PYTHON -m mlops.data.check {{ params.usecase }}`. The `train_evaluate` task depends on successful
completion of this validation task, so a failed check blocks training and all later tasks.

This pre-training data validation is separate from **model Gate 1**, which evaluates trained model
metrics after training. The model promotion CLI now has three explicit stages:

```powershell
.venv\Scripts\python.exe -m mlops.registry.promote churn --stage gate1
.venv\Scripts\python.exe -m mlops.registry.promote churn --stage gate2
.venv\Scripts\python.exe -m mlops.registry.promote churn --stage promote
```

Gate 1 reads the configured AUC/recall thresholds and places an accepted candidate under `staging`;
it does not change `production`. Gate 2 requires an existing `production` alias, then checks the
staging and production model signatures against the churn feature schema, loads both models, and
requires finite, valid class probabilities on the same held-out feature rows. Prediction comparison
and measured latency are recorded as informational observations only; they do not decide the result.
Missing baseline, incompatible signatures, load/prediction errors, or invalid prediction outputs
prevent promotion. The final `promote` stage rechecks accepted Gate 1/Gate 2 tags and that Gate 2's
production baseline is still current before updating `previous_production` and `production` aliases.
Rejected gates leave the production alias unchanged. CLI exit codes are 0 for accepted, 1 for a
gate rejection, and 2 for missing registry state or an operational/configuration error.

Gate 2 deliberately requires a production baseline, so a registry with no production model cannot
reach production through gate2/promote. For a use case's first production version run
`python -m mlops.registry.promote <usecase> --stage bootstrap` after Gate 1: it refuses when a
production alias exists, requires an accepted Gate 1, applies the Gate 2 objective checks to the
staged model alone, and tags the version `bootstrap=first_production`. The Airflow training DAG orders data validation, training,
Gate 1, Gate 2, guarded promotion, and API reload; a rejected gate skips downstream tasks. DAG import
and task behavior should be verified separately from a live training/retraining run.

Troubleshooting: a missing file reports the configured dataset name and asks you to place the CSV under
`data/raw/` or set `DATA_PATH`. Schema failures identify the missing or invalid fields in the JSON
`failures` list. For an Airflow validation failure, inspect the `validate_data` task log before retrying.

## Local Airflow (Stage G infrastructure)

Airflow 2.10.5 runs as an optional overlay. It uses a dedicated metadata PostgreSQL database and a
separate `/opt/airflow/mlops-venv` for project commands. The Airflow services join the same Compose
network as the API, MLflow, and Prometheus when all three files below are used together. The DAGs are
mounted read-only; dataset and MLflow artifact paths are shared with the stack.

Copy `.env.example` to `.env` if needed, then set unique local values for `AIRFLOW_DB_PASSWORD`,
`AIRFLOW_ADMIN_PASSWORD`, and `AIRFLOW_SECRET_KEY`. This does not require replacing an existing `.env`.
For Linux hosts, set `AIRFLOW_UID` to the host UID that owns the shared artifact volume.
`ADMIN_TOKEN` is optional for local use; set a nonempty value in production and use the same value for
the API and Airflow services.
The `reload_api` task sends it as `X-Admin-Token` to `POST /admin/reload`. The endpoint forces the API
router to re-check the MLflow `production` alias immediately; normal API requests also poll the alias
every 30 seconds by default (`MODEL_POLL_SECONDS` can change that interval).

```powershell
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml -f docker-compose.airflow.yml config
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml -f docker-compose.airflow.yml config --services
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml -f docker-compose.airflow.yml build airflow-webserver airflow-scheduler
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml -f docker-compose.airflow.yml up -d airflow-db airflow-init airflow-webserver airflow-scheduler
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml -f docker-compose.airflow.yml ps
```

Open `http://localhost:8080` with user `admin` and the configured password. Check the Airflow health
endpoint at `http://localhost:8080/health` and confirm `training_dag`, `ingest_dag`, and
`monitoring_dag` appear before unpausing schedules. The pre-training data-check command is implemented
and can be verified independently as above. The post-training Gate 1/Gate 2/promotion interfaces are
implemented, but DAG visibility and unit tests do not prove that the complete training/retraining
pipeline, real MLflow artifact loading, or API reload has been verified end to end.

## CI/CD (Stage J) — GitHub Actions
Status 2026-12-10: **CI and CD both green on GitHub.** First CI run needed four fixes (PR #17: trivy-action tag, `airflow db migrate` before the DAG tests, list `skip_on_exit_code` in Airflow 2.10, `apt-get upgrade` for openssl in the api/mlflow images; airflow image scan made report-only).
First CD run (manual, `main` at `3abe2c4`): four images pushed to ECR with the SHA tag + `latest`, SSM deploy on the instance recreated api, mlflow, Airflow and the monitoring overlay from ECR, `/ready` returned churn v3. Then the instance was stopped.

### What runs
| Workflow | When | What |
|---|---|---|
| `.github/workflows/ci.yml` | every PR, push to `main`, manual | `lint` (ruff), `test` (pytest on Python 3.12), `dags` (Airflow 2.10.5 DagBag import + `tests/integration/test_dags.py`), `compose` (all compose combinations validate), `images` (build `api`, `mlflow`, `airflow` + Trivy, fails on HIGH/CRITICAL that have a fix) |
| `.github/workflows/cd.yml` | CI succeeded on a push to `main`, or manual (`Run workflow`, option `deploy`) | build `mlops-api`, `mlops-trainer` (same Dockerfile), `mlops-mlflow` and `mlops-airflow`, push to ECR with tags `<commit SHA>` and `latest`, then redeploy the EC2 stack through SSM (`git reset --hard <SHA>`, `compose pull`, `up -d --no-build`, wait for `/health`) |

No AWS keys anywhere: GitHub gets short-lived credentials from an IAM role (OIDC), the instance is reached through SSM, not SSH (port 22 stays closed to everyone but the owner's IP). CD does nothing until the repository variable `CD_ENABLED` is `true`, so merging the workflows cannot break `main`.
If the instance is stopped (cost control), CD still pushes the images and skips the deploy with a warning; after starting the instance follow F4 (`pull` + `up -d --no-build`).

Local equivalents: `ruff check .`, `python -m pytest tests -q`, `docker compose -f docker-compose.yml config -q`, `docker build -f docker/serving/Dockerfile .`.

### J1. One-time AWS setup (laptop, PowerShell; account-changing, run it yourself)
Replace `<ACCOUNT_ID>`, `<REGION>` (`ap-southeast-2`), `<INSTANCE_ID>` in the two JSON files under `infra/github-oidc/` first (do not commit the filled copies if you consider the account id private; it is not a secret).
```powershell
# 1. Let AWS trust GitHub's tokens (once per account; skip if it already exists)
aws iam create-open-id-connect-provider --url https://token.actions.githubusercontent.com --client-id-list sts.amazonaws.com
# 2. Role that only this repo's `production` environment can assume
aws iam create-role --role-name mlops-github-actions --assume-role-policy-document file://infra/github-oidc/trust-policy.json
aws iam put-role-policy --role-name mlops-github-actions --policy-name cd --policy-document file://infra/github-oidc/permissions-policy.json
aws iam get-role --role-name mlops-github-actions --query Role.Arn --output text     # -> AWS_ROLE_ARN
# 3. Let the instance receive SSM commands (adds the SSM agent permissions to the existing instance role)
aws iam attach-role-policy --role-name mlops-ec2-role --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
# 4. The instance must show up as Online (Ubuntu AMIs ship the agent; may take a few minutes after the policy is attached)
aws ssm describe-instance-information --region <REGION> --query "InstanceInformationList[].[InstanceId,PingStatus]" --output text
```
GitHub now puts immutable ids in the token subject: `repo:<owner>@<owner_id>/<repo>@<repo_id>:environment:production` (already filled in `trust-policy.json`).
If CD fails with `Not authorized to perform sts:AssumeRoleWithWebIdentity`, read the subject GitHub really sent from CloudTrail and copy it into the trust policy (`aws iam update-assume-role-policy ...`):
`aws cloudtrail lookup-events --region <REGION> --lookup-attributes AttributeKey=EventName,AttributeValue=AssumeRoleWithWebIdentity --max-results 1` (field `userIdentity.userName`).
If step 4 stays empty: on the instance run `sudo snap list amazon-ssm-agent` (or `systemctl status amazon-ssm-agent`) and make sure it has outbound HTTPS.

### J2. GitHub settings (browser, repo owner)
1. Settings -> Environments -> New environment `production` (optionally add yourself as required reviewer to approve every deploy; the name must match the trust policy).
2. Settings -> Secrets and variables -> Actions -> **Variables** (not secrets): `AWS_REGION`, `AWS_ROLE_ARN`, `EC2_INSTANCE_ID`, and last `CD_ENABLED=true`.
   These may live in the `production` environment, except `CD_ENABLED`: it is read by the job-level `if`, before the environment is loaded, so it must be a **repository** variable (otherwise CD is silently skipped).
   The EC2 stack of F9 (monitoring + Airflow) needs `DEPLOY_COMPOSE_FILES=-f docker-compose.yml -f docker-compose.prod.yml -f docker-compose.monitoring.yml -f docker-compose.airflow.yml -f docker-compose.airflow.prod.yml`;
   with fewer files a deploy recreates `api` without the prediction log and leaves Airflow on its old image. The deploy runs as root through SSM, so `aws`, `docker` and `curl` must be on root's PATH (check once: `sudo bash -lc 'which aws docker curl'`).
3. Settings -> Branches -> protect `main`: require a pull request and the status checks `lint`, `test`, `dags`, `compose`, `images (api)`, `images (mlflow)`, `images (airflow)`.
4. The repo must be cloned on the instance at `/home/ubuntu/NT132-MLOps` with a working `.env` (F4). A private repo needs a deploy key or token on the instance for `git fetch`; the public repo needs nothing.

### J3. Verify and operate
1. Open a PR: the five CI jobs must run. Fix findings in the PR (a Trivy finding that cannot be fixed yet goes into `.trivyignore` with a reason and a review date).
2. Merge to `main`: CI runs again, then CD. In the Actions log of CD check the push step, the SSM output (`/health` ok, `docker compose ps`) and from the laptop `curl http://<EC2_PUBLIC_IP>:8000/ready`.
3. Bad deploy / rollback of the code: revert the commit on `main` (CI + CD redeploy the previous code). The model itself is rolled back separately with `python -m mlops.registry.rollback churn`.
4. Manual run: Actions -> CD -> Run workflow on `main` (other branches are ignored; untick `deploy` to push images only).
5. Record the result of the first real run (run id, duration, any failures) in this section.

### Known limits
- `docker-compose.prod.yml` pulls `:latest`; the SHA tag is kept in ECR for traceability, but there is no one-click "deploy SHA X".
- CD builds and pushes four images (`mlops-api`, `mlops-trainer`, `mlops-mlflow`, `mlops-airflow`); which overlays are redeployed is decided only by `DEPLOY_COMPOSE_FILES` (J2). The `mlops-airflow` ECR repository and its push permission must exist before the first run (F9, `infra/github-oidc/permissions-policy.json`).
- Trivy on the `airflow` image is report-only (decided 2026-12-10): its HIGH findings are in Go binaries of the upstream `apache/airflow` base image, which only a base-image bump can fix. `api` and `mlflow` still fail on fixable HIGH/CRITICAL (their Dockerfiles run `apt-get upgrade`); the accepted mlflow CVE is explained in `.trivyignore`.
- Trivy results depend on the CVE database at run time; a new HIGH CVE can turn a green `main` red without a code change. That is intended; fix the dependency or document the exception.
- `tests/unit/test_trigger_retrain.py` has an Airflow test that is skipped in the `test` job (Airflow is not installed there); the `dags` job covers the DAG imports instead.
- ruff runs with the classic rule set (`E4,E7,E9,F`, see `pyproject.toml`); three existing findings in other members' files are ignored per file until their owners fix them.
