# Stage G — Airflow orchestration: giải thích

Tài liệu này giải thích Stage G làm gì, vì sao làm, và các phần ghép với nhau thế nào. Chi tiết lệnh chạy nằm ở `docs/runbook.md` (mục "Airflow (Stage G)"), kế hoạch và checkbox ở `docs/BUILD_PLAN.md`.

> **Trạng thái (cập nhật 2026-12-07, code của `main`):** đã chạy thật trên Docker: webserver và scheduler healthy, cả 3 DAG import không lỗi, `training_dag` cho use case `fraud` chạy xanh cả 6 task (fraud v2 lên `production`, v1 thành `previous_production`, API reload). Chưa redeploy EC2 (chủ động bỏ qua).
>
> Bản đầu (2026-11-25) của tài liệu này mô tả thiết kế trên nhánh `feat/airflow`. Code đó sau được đưa vào `main` và chỉnh lại (Gate 2 chỉ kiểm tra khách quan, tách bước promote, hỗ trợ nhiều use case); các mục bên dưới đã sửa theo code hiện tại.

---

## 1. Stage G giải quyết vấn đề gì?

Trước Stage G, muốn có một model mới trong production thì người vận hành phải tự gõ lệnh theo thứ tự:

```
train  ->  promote  ->  (hy vọng API tự nhận model mới)
```

Hai vấn đề:

1. **Thủ công, không có lịch sử chạy.** Không ai biết lần train gần nhất chạy lúc nào, bước nào lỗi, vì sao model bị từ chối.
2. **Quy trình quá ngắn.** Model đạt Gate 1 (chỉ nhìn metric offline AUC/recall) là lên production ngay, không có bước kiểm tra "model này thật sự chạy ổn khi được load và gọi không".

Stage G làm ba việc:

| # | Việc | Kết quả |
|---|---|---|
| 1 | Đưa pipeline vào **Airflow DAG** | Một nút bấm chạy cả pipeline, có UI, log từng bước, retry, lịch sử |
| 2 | Thêm **staging + Gate 2** | Model đi `candidate -> staging -> production`, có bước kiểm tra tự động thứ hai |
| 3 | **API tự nhận model mới** | Không cần restart API sau khi promote |

Stage G **không** làm: tự động retrain khi drift, rollback tự động (đó là Stage I), DAG monitoring, deploy lên EC2.

---

## 2. Vòng đời model (alias trong MLflow Registry)

```
 train
   |
   v
 candidate --[Gate 1: metric offline]--> staging --[Gate 2: kiểm tra tự động]--> production
                |                                        |                          (cũ -> previous_production)
                v                                        v
        từ chối: gắn tag, bỏ alias               từ chối: gắn tag, bỏ alias
        production giữ nguyên                    production giữ nguyên
```

- Alias thay cho "stage" cũ của MLflow (đã deprecated).
- Gate 1 đạt thì alias chuyển `candidate` -> `staging`; promote đạt thì `production` trỏ sang version mới, version cũ thành `previous_production`. Gate bị từ chối thì không đổi alias nào, production giữ nguyên.
- Kết quả và lý do được ghi thành **tag** trên model version: Gate 1 là `gate1` (và `gate` cho dashboard cũ), `gate_reasons`; Gate 2 là `gate2`, `gate2_reasons`, `gate2_production_version` (production dùng làm mốc), `gate2_observations`. Xem trong MLflow UI.

### Gate 1 (đã có từ Stage C, tổng quát hóa ở Stage K)
Nhìn metric đo lúc train, ngưỡng ở mục `gate` trong `usecases/<usecase>/config.yaml`. Với churn: `auc >= 0.80`, `recall >= 0.60`, và AUC không tệ hơn production hiện tại. Use case khác dùng metric của mình (ví dụ fraud dùng PR-AUC, forecast dùng RMSE).

### Gate 2 (`src/mlops/training/staging_check.py`)
Cần một model `production` làm mốc. Load cả model `staging` và `production`, chạy trên **cùng toàn bộ tập held-out** của use case:

| Kiểm tra | Ý nghĩa |
|---|---|
| Signature | Cột đầu vào (MLflow signature) của cả hai model khớp cột feature của use case |
| Dữ liệu kiểm tra | Tập held-out không rỗng, cột đúng thứ tự |
| Output hợp lệ | Classification: xác suất trong [0, 1], không NaN/inf, mỗi dòng cộng lại bằng 1. Regression/ranking: mỗi dòng một số hữu hạn |

So sánh với production (tỉ lệ dự đoán dương, độ đồng thuận, độ lệch trung bình) và độ trễ chỉ được **ghi lại để tham khảo** (`gate2_observations`), không dùng để quyết định. Lý do: nhóm chưa chốt ngưỡng cho các con số này, nên không áp ngưỡng tự đặt. (Bản đầu trên nhánh `feat/airflow` có ngưỡng positive rate 0.05–0.70, độ lệch <= 0.25, p95 <= 500 ms; đã bỏ khi đưa vào `main`.)

Use case **chưa có production** (lần đầu) không qua được Gate 2. Khi đó chạy tay một lần `python -m mlops.registry.promote <usecase> --stage bootstrap` sau Gate 1: chỉ chạy khi chưa có production, áp các kiểm tra trên cho riêng model staging, rồi gắn tag `bootstrap=first_production`.

---

## 3. Các thành phần

```
                      Airflow (container)
   +----------------------------------------------------------+
   |  webserver (UI :8080)     scheduler (LocalExecutor)      |
   |                                                          |
   |  training_dag:                                           |
   |   validate_data -> train_evaluate -> gate1_to_staging    |
   |     -> gate2_check            (dừng, model ở staging)    |
   |  promote_dag (bấm tay): promote_production -> reload_api |
   |                                                          |
   |  mỗi task = BashOperator gọi  $MLOPS_PYTHON -m ...       |
   |                       |                                  |
   |                       v                                  |
   |            mlops-venv (Python riêng, có sklearn/xgboost/ |
   |            mlflow)  -- tách khỏi Python của Airflow      |
   +-----------------------|----------------------------------+
                           | HTTP                    ^ metadata
                           v                         |
   mlflow server <---- registry/aliases        airflow-db (Postgres riêng)
        |
        v
   api (FastAPI)  <---- POST /admin/reload  (task cuối của DAG)
```

### 3.1. Hai DAG (`airflow/dags/`)

**`training_dag`** (chạy tay, `schedule=None`; Stage I sẽ tự kích hoạt khi có drift):

| Task | Lệnh thực chạy | Làm gì |
|---|---|---|
| `validate_data` | `python -m mlops.data.check <usecase>` | Kiểm tra dữ liệu tồn tại, đúng schema (cùng code path với train) |
| `train_evaluate` | `python -m usecases.<usecase>.train` | Train các model của use case, log MLflow, đăng ký model tốt nhất làm `candidate` |
| `gate1_to_staging` | `python -m mlops.registry.promote <usecase> --stage gate1` | Gate 1 -> alias `staging` |
| `gate2_check` | `python -m mlops.registry.promote <usecase> --stage gate2` | Gate 2, chỉ kiểm tra và ghi tag, chưa đổi alias |

**`promote_dag`** (chỉ chạy tay, quyết định 2026-12-14: đưa lên production phải có người duyệt; rollback vẫn tự động):

| Task | Lệnh thực chạy | Làm gì |
|---|---|---|
| `promote_production` | `python -m mlops.registry.promote <usecase> --stage promote` | Kiểm tra lại tag Gate 1/2 và mốc production, rồi đổi `production` / `previous_production`. Bị từ chối thì task *failed* (đỏ) để người bấm thấy |
| `reload_api` | `python -m mlops.serving.reload_client` | Báo API đọc lại alias `production` (retry 2 lần) |

Điểm cần nhớ: **model bị gate từ chối không làm DAG "fail"**. CLI thoát với mã 1, task được đặt `skip_on_exit_code=1` nên hiện là *skipped* (cùng các task phía sau), production giữ nguyên. Mã 2 (không có gì để promote) và mọi lỗi khác vẫn là *failed*.

DAG nhận tham số `usecase` (mặc định `churn`): truyền `--conf '{"usecase": "fraud"}'` (hoặc `forecast`, `recsys`) để chạy use case khác.

**`ingest_dag`**: chạy `@daily`, chỉ gồm `validate_data`. Báo sớm nếu dữ liệu mất hoặc sai schema, trước khi ai đó bắt đầu train.

### 3.2. Vì sao dùng venv riêng thay vì cài thẳng vào Airflow?
Airflow ghim rất nhiều phiên bản thư viện; scikit-learn/xgboost/pandas/mlflow của dự án cũng ghim phiên bản riêng. Cài chung dễ xung đột. Nên image Airflow có `/opt/airflow/mlops-venv` chứa stack ML, DAG chỉ gọi `$MLOPS_PYTHON`. File DAG không import `mlops`/`mlflow`/`sklearn`.

### 3.3. Docker (`docker/airflow/Dockerfile`, `docker-compose.airflow.yml`)
- Image: `apache/airflow:2.10.5-python3.12` + `mlops-venv`.
- Overlay chạy thêm 4 service: `airflow-db` (Postgres riêng, **không** đụng volume Postgres của MLflow), `airflow-init` (chạy một lần: migrate DB, tạo user `admin`), `airflow-webserver` (chỉ mở `127.0.0.1:8080`), `airflow-scheduler`.
- Cùng volume `mlartifacts` với MLflow/API (để ghi artifact), mount `./data` chỉ đọc (để train và Gate 2 đọc CSV).
- Mật khẩu/secret lấy từ `.env`, không có trong repo.
- Là overlay riêng nên `docker compose up` bình thường không bị ảnh hưởng. Scheduler phụ thuộc service `prometheus`, nên phải chạy cùng `docker-compose.monitoring.yml`.

### 3.4. API tự nhận model mới (`src/mlops/serving/`)
Trước đây router hỏi MLflow alias `production` ở **mọi request**. Giờ:
- Tin kết quả tra alias trong `MODEL_POLL_SECONDS` giây (mặc định 30), giảm tải cho MLflow.
- `POST /admin/reload` ép tra lại ngay cho mọi use case API đang serve (`SERVE_USECASES`, mặc định chỉ churn). DAG gọi endpoint này ở task cuối nên model mới có hiệu lực tức thì.
- Nếu đặt `ADMIN_TOKEN`, endpoint đòi header `X-Admin-Token` (nên đặt khi cổng API truy cập được từ ngoài).
- Nếu quên reload, polling vẫn bắt kịp sau tối đa 30 giây.

---

## 4. Danh sách file thay đổi

| File | Việc |
|---|---|
| `airflow/dags/training_dag.py`, `ingest_dag.py` | DAG mới |
| `docker/airflow/Dockerfile`, `docker-compose.airflow.yml` | Image và overlay Airflow |
| `src/mlops/registry/promote.py` | `gate1_candidate`, `gate2_staging`, `promote_staging` (+ `bootstrap_production` từ Stage K), CLI `--stage gate1/gate2/promote/bootstrap` |
| `src/mlops/training/staging_check.py` | Logic Gate 2 (hàm thuần, không phụ thuộc MLflow) |
| `src/mlops/data/check.py` | CLI kiểm tra dữ liệu |
| `src/mlops/serving/router.py`, `app.py`, `reload_client.py` | Polling, `/admin/reload`, client gọi reload |
| `docker-compose.yml`, `.env.example` | `ADMIN_TOKEN`, biến Airflow |
| `tests/unit/test_staging_check.py` (mới); `tests/integration/test_training.py`, `test_api.py`, `test_dags.py`, `tests/conftest.py` | Test |
| `docs/BUILD_PLAN.md`, `docs/runbook.md`, `docs/DEVELOPMENT.md`, `CLAUDE.md` | Cập nhật tài liệu |

Không có Airflow vẫn chạy được cùng luồng: service `trainer` và `make promote` gọi lần lượt `--stage gate1`, `--stage gate2`, `--stage promote`. Lưu ý `promote` không tham số chỉ chạy bước `promote`, không chạy hai gate.

---

## 5. Cách chạy (khi đã có Docker Desktop)

```powershell
# .env: thêm AIRFLOW_DB_PASSWORD, AIRFLOW_ADMIN_PASSWORD, AIRFLOW_SECRET_KEY (giá trị của bạn)
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml -f docker-compose.airflow.yml up -d --build
# Mở http://localhost:8080 (admin), bật (unpause) training_dag, bấm Trigger (có thể kèm config {"usecase": "fraud"})
```

Kết quả mong đợi: 6 task xanh; trong MLflow UI model của use case có version mới mang alias `production`, version cũ mang `previous_production`; `GET /ready/<usecase>` của API trả version mới (nếu use case nằm trong `SERVE_USECASES`).

Thử đường từ chối: hạ thấp ngưỡng trong `config.yaml` (ví dụ `min_auc: 0.999`) rồi trigger lại, task `gate1_to_staging` sẽ *skipped*, production không đổi, lý do nằm trong tag `gate_reasons`.

---

## 6. Đã kiểm chứng và việc còn lại

Đã kiểm chứng (2026-12-07, Docker local):
- Image Airflow build được, webserver và scheduler healthy, 3 DAG import không lỗi.
- `training_dag` cho `fraud` chạy trọn 6 task, bao gồm `mlflow.models.get_model_info` đọc signature và `reload_api`.
- Toàn bộ test suite chạy qua (test import DAG trong `tests/integration/test_dags.py` bị skip trên máy không cài Airflow).

Còn lại:
- Chưa thử nhánh từ chối (gate trả mã 1 -> task *skipped*) trong Airflow thật; logic `skip_on_exit_code` mới được kiểm tra qua cấu hình DAG.
- DAG chưa có bước bootstrap cho use case chưa có production (làm tay một lần).
- Chưa có override production cho Airflow (ảnh ECR, artifact S3), và Airflow cần thêm khoảng 2 GB RAM, nên dùng EC2 >= t3.xlarge. Redeploy EC2 được bỏ qua theo yêu cầu.
- Để Stage I làm tiếp: tự trigger `training_dag` khi drift, rollback tự động, `monitoring_dag`.
