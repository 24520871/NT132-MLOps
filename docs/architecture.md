# Kiến trúc hệ thống (bản đã chạy, 2026-12-14)

Trang này mô tả hệ thống **đã chạy thật** trên EC2. README mục 4 là sơ đồ dự kiến trong proposal.
Lệnh chạy nằm trong `docs/runbook.md`, quá trình xây dựng nằm trong `docs/BUILD_PLAN.md`.

## 1. Thành phần và nơi chạy

```mermaid
flowchart LR
    dev["Laptop / GitHub repo"] -->|push, PR| gha["GitHub Actions<br/>CI: ruff, pytest, DAG check, Trivy<br/>CD: build 4 image"]
    gha -->|OIDC, role mlops-github-actions| ecr["Amazon ECR<br/>mlops-api, mlops-mlflow,<br/>mlops-trainer, mlops-airflow"]
    gha -->|SSM Run Command:<br/>git pull + compose up| ec2

    subgraph ec2["EC2 (1 máy, docker compose 5 file)"]
        api["FastAPI api :8000<br/>/predict/{usecase}"]
        mlflow["MLflow server :5000"]
        pg[("PostgreSQL<br/>MLflow metadata")]
        af["Airflow webserver :8080<br/>+ scheduler (LocalExecutor)"]
        afdb[("PostgreSQL<br/>Airflow metadata")]
        prom["Prometheus :9090"]
        graf["Grafana :3000"]
        ne["node-exporter"]
    end

    ecr -->|pull image| ec2
    mlflow --> pg
    mlflow -->|artifact model| s3[("Amazon S3<br/>bucket nt132-mlops")]
    af --> afdb
    af -->|train, gate, promote| mlflow
    af -->|POST /admin/reload| api
    api -->|load alias production| mlflow
    prom -->|scrape /metrics| api
    prom --> ne
    graf --> prom
    graf -->|bảng gate| pg
    user["Người dùng / client"] -->|HTTP :8000| api
```

| Thành phần | Vai trò trong hệ thống | Mã nguồn |
|---|---|---|
| FastAPI | Một process phục vụ nhiều use case (`SERVE_USECASES`): `/predict`, `/ready`, `/feedback` theo use case; `/health`, `/metrics`, `/admin/reload` dùng chung | `src/mlops/serving/`, `usecases/<uc>/serving.py` |
| MLflow + PostgreSQL + S3 | Lưu run, metric, model registry (alias), artifact model trên S3 | `docker/mlflow/` |
| Airflow | 4 DAG: `ingest_dag` (@daily, kiểm tra dữ liệu), `training_dag`, `promote_dag` (bấm tay), `monitoring_dag` (@hourly) | `airflow/dags/` |
| Prometheus + Grafana | Metric API (rate, 5xx, latency, version, kết quả dự đoán theo use case), drift, recall; dashboard "MLOps - overview" | `infra/prometheus/`, `infra/grafana/` |
| Drift | SciPy (KS cho cột số, chi-square cho cột phân loại) trên prediction log thật của API (churn) | `src/mlops/monitoring/` |
| DVC | Version dữ liệu (`data/raw/*.dvc`) | `data/` |
| GitHub Actions | CI mỗi PR; CD sau CI xanh trên `main` | `.github/workflows/` |
| Thông báo email | Gmail SMTP: gate từ chối, model chờ duyệt, đã promote, rollback (hoặc rollback bị chặn), retrain, task lỗi | `src/mlops/notify.py` |

Bảo mật: Airflow, MLflow, Grafana, Prometheus chỉ nghe trên `127.0.0.1` của EC2, xem qua SSH tunnel. Không có AWS key lâu dài:
GitHub dùng OIDC, EC2 dùng instance role (S3, ECR read, SSM).

## 2. Vòng đời model

```mermaid
flowchart TD
    data["validate_data<br/>(schema, dữ liệu thật)"] --> train["train_evaluate<br/>train nhiều model, log MLflow,<br/>model tốt nhất = alias candidate"]
    train --> g1{"Gate 1<br/>ngưỡng metric, không tệ hơn production"}
    g1 -->|đạt| stg["alias staging"]
    g1 -->|không đạt| keep["skipped, production giữ nguyên"]
    stg --> g2{"Gate 2<br/>schema, load được, dự đoán hợp lệ"}
    g2 -->|không đạt| keep
    g2 -->|đạt| wait["Chờ duyệt<br/>(Grafana: bảng Quality gate and approval)"]
    wait -->|người bấm promote_dag| prod["alias production<br/>bản cũ = previous_production<br/>API reload"]
    prod --> mon{"monitoring_dag mỗi giờ"}
    mon -->|5xx, p95, recall tụt<br/>trong 24 h sau promote| rb["Rollback tự động<br/>production = previous_production"]
    mon -->|drift, hoặc recall tụt sau 24 h| data
```

- `training_dag` dừng sau Gate 2. Đưa lên production **luôn là bước tay** (`promote_dag`), rollback **luôn tự động**.
- `promote_dag` từ chối (task đỏ) nếu version ở `staging` chưa qua Gate 1 + Gate 2 hoặc production đã đổi từ lúc chạy Gate 2.
- Model đầu tiên của một use case chưa có mốc production để so: promote một lần bằng `promote <uc> --stage bootstrap`.
- Ngưỡng (đã chốt 2026-12-14): AUC >= 0.80, recall >= 0.60 (churn); rollback khi recall tụt 0.05, p95 gấp 2, trong 24 h.
  Ngưỡng của từng use case nằm trong `usecases/<uc>/config.yaml`.

## 3. Use case

| Use case | Dữ liệu | Model production | Monitoring |
|---|---|---|---|
| churn | IBM Telco Customer Churn | tốt nhất theo AUC (logistic regression / XGBoost) | đủ: metric API, drift, recall, rollback, retrain |
| fraud | ULB Credit Card Fraud | tốt nhất theo PR-AUC (logistic regression / XGBoost) | metric API + phân bố dự đoán |
| forecast | Kaggle Store Item Demand (không commit) | tốt nhất theo RMSE | metric API + phân bố giá trị dự báo |
| recsys | MovieLens ml-latest-small | tốt nhất theo precision@10 | metric API + tỉ lệ known/cold-start |

Mỗi use case chỉ là một thư mục `usecases/<uc>/` với cùng giao diện (data, model, train, serving, config); DAG và API nhận tên use case
làm tham số. Chi tiết và kết quả: `docs/USECASES.md`.
