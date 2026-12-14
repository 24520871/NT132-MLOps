# Use cases — dataset và model (Stage K)

Ghi chú cho cả nhóm: mỗi use case dùng dataset nào, lấy ở đâu, model nào, metric nào, kết quả thật đo được.
Số liệu bên dưới là kết quả **train trên dữ liệu thật** (local, 2026-12-01), không phải dữ liệu giả.
Dữ liệu giả chỉ dùng trong `tests/` (fixture nhỏ trong bộ nhớ / file tạm) và không bao giờ dùng để báo kết quả.

## Tổng quan

| Use case | Task | Dataset | Model so sánh | Chọn model theo | Endpoint |
|---|---|---|---|---|---|
| churn | classification | IBM Telco Customer Churn | Logistic Regression, XGBoost | AUC | `POST /predict/churn` |
| fraud | classification (rất lệch lớp) | ULB Credit Card Fraud | Logistic Regression (class_weight), XGBoost (scale_pos_weight) | PR-AUC | `POST /predict/fraud` |
| forecast | regression (time series) | Kaggle Store Item Demand | Ridge (log target), XGBoost Regressor (log target) | RMSE (thấp hơn tốt hơn) | `POST /predict/forecast` |
| recsys | ranking (top-k) | MovieLens ml-latest-small | Popularity, PureSVD (TruncatedSVD) | precision@10 | `POST /predict/recsys` |

## Fraud — phát hiện giao dịch gian lận

- **Dataset**: ULB "Credit Card Fraud Detection" (giao dịch thẻ châu Âu, 9/2013, 2 ngày).
  284,807 giao dịch, 492 fraud (0.17 %). Cột: `Time`, `V1..V28` (PCA, chủ dữ liệu đã ẩn feature gốc), `Amount`, `Class`.
  - Nguồn đã dùng: OpenML dataset 1597 (bản giống hệt Kaggle `mlg-ulb/creditcardfraud`, tải không cần login, MD5 ARFF `178bcf9bb1f31a3dfe12d0e577884add`), chuyển ARFF -> CSV đúng format Kaggle.
  - File: `data/raw/creditcard.csv.gz` (**đã commit**, nén gzip 68 MB vì CSV gốc 150 MB vượt giới hạn 100 MB/file của GitHub; pandas đọc thẳng `.csv.gz`).
- **Xử lý**: bỏ `Time` (giây tính từ giao dịch đầu trong cửa sổ 2 ngày, không dùng được cho giao dịch mới); `Amount` -> `log1p` rồi chuẩn hóa; `V1..V28` chuẩn hóa. Chia stratified 80/20, seed 42.
- **Model**: Logistic Regression `class_weight=balanced` (C=0.1) và XGBoost (400 cây, depth 5, `scale_pos_weight = (neg/pos)^0.5`).
- **Metric**: PR-AUC (average precision) là metric chính vì lớp dương rất hiếm (ROC-AUC dễ cao ảo), kèm recall, precision, F1, ROC-AUC.
- **Kết quả thật (test 56,962 dòng, 98 fraud)**:

  | Model | PR-AUC | ROC-AUC | Recall | Precision | F1 |
  |---|---|---|---|---|---|
  | logreg | 0.7061 | 0.9705 | 0.9184 | 0.0583 | 0.1096 |
  | **xgboost (chọn)** | **0.8807** | 0.9799 | 0.8367 | 0.8723 | 0.8542 |

  Logreg bắt được nhiều fraud hơn nhưng báo động sai rất nhiều (precision 6 %), nên XGBoost tốt hơn hẳn khi dùng thật.
- **Gate 1 (đề xuất, nhóm cần chốt)**: `min_pr_auc 0.70`, `min_recall 0.75`, không kém production về PR-AUC.

## Forecast — dự báo nhu cầu bán hàng

- **Dataset**: Kaggle "Store Item Demand Forecasting Challenge" (`demand-forecasting-kernels-only`), file `train.csv`:
  913,000 dòng, 5 năm (2013-01-01 .. 2017-12-31), 10 cửa hàng x 50 mặt hàng, cột `date, store, item, sales`.
  - Cần login Kaggle nên **mỗi người tự tải**, đổi tên thành `data/raw/store_item_demand_train.csv`. **Không commit**: đây là dữ liệu cuộc thi Kaggle và repo đang public.
  - Đã có file (do người dùng cung cấp 2026-12-01), data check pass: 913,000 dòng.
- **Xử lý**: `date` giữ dạng `YYYY-MM-DD`; feature lịch (năm, tháng, ngày, thứ, ngày trong năm, tuần, cuối tuần) được tính **bên trong pipeline**, nên API chỉ cần `date, store, item`. Chia theo thời gian: **90 ngày cuối làm test**, không xáo trộn (không lộ dữ liệu tương lai).
- **Model** (cả hai học trên `log1p(sales)` rồi `expm1`, nên hiệu ứng là nhân: cửa hàng x mặt hàng x thứ x tháng):
  - Ridge: one-hot store/item/thứ/tháng + xu hướng năm.
  - XGBoost Regressor: 500 cây, depth 8, feature lịch + store/item dạng số.
- **Metric**: MAE, RMSE (chọn model), sMAPE (metric của cuộc thi Kaggle), R^2.
- **Kết quả thật (test = 90 ngày cuối, 2017-10-03 .. 2017-12-31, 45,000 dòng; doanh số trung bình khoảng 56/ngày)**:

  | Model | MAE | RMSE | sMAPE (%) | R^2 |
  |---|---|---|---|---|
  | **ridge (chọn)** | **5.8445** | **7.5607** | 12.2959 | 0.9294 |
  | xgboost | 5.8559 | 7.6052 | 12.3630 | 0.9285 |

  Hai model gần như ngang nhau: dữ liệu này chủ yếu là cửa hàng x mặt hàng x thứ x tháng nhân với nhau,
  nên Ridge trên log đã bắt đủ; XGBoost không có thêm lag nên không vượt được.
- **Gate 1 (đề xuất)**: `max_mae 10`, `max_rmse 13`, RMSE không cao hơn production. Model thật đạt dư
  khá xa; nhóm có thể siết lại (ví dụ `max_rmse 9`) khi chốt.
- Lưu ý: model không dùng lag (doanh số các ngày trước) để API đơn giản, chỉ cần ngày/cửa hàng/mặt hàng; đổi lại độ chính xác thấp hơn các lời giải top Kaggle.

## Recsys — gợi ý phim

- **Dataset**: MovieLens `ml-latest-small` (GroupLens, bản 9/2018): 100,836 rating, 610 user, 9,742 phim, rating 0.5–5 sao.
  - Tải từ `https://files.grouplens.org/datasets/movielens/ml-latest-small.zip` (MD5 khớp file `.md5` của GroupLens), lấy `ratings.csv` + `movies.csv` (tên phim) + `README.txt` vào `data/raw/movielens/` (**đã commit**). Giấy phép GroupLens cho phép phân phối lại nếu giữ nguyên điều kiện giấy phép (README đi kèm), chỉ dùng cho nghiên cứu, không thương mại, phải trích dẫn khi công bố.
- **Xử lý**: bỏ user có < 5 rating (MovieLens small không có user nào như vậy); chia 80/20 ngẫu nhiên **stratified theo user** (user nào cũng có rating ở cả train và test), seed 42.
- **Model** (viết theo interface scikit-learn để platform train/log/serve như model khác):
  - Popularity: xếp phim theo số người thích (rating >= 4), giống nhau cho mọi user.
  - PureSVD (Cremonesi et al., 2010): TruncatedSVD 50 thành phần của ma trận user x phim (chưa xem = 0); điểm = giá trị tái tạo.
  - Cả hai loại bỏ phim user đã rating. User mới (cold start) nhận danh sách popularity.
- **Metric**: precision@10 (chọn model), recall@10, NDCG@10, hit rate@10, catalog coverage. Phim "liên quan" = phim ở tập test user chấm >= 4.
- **Kết quả thật (599 user có phim liên quan trong test)**:

  | Model | precision@10 | recall@10 | NDCG@10 | hit rate@10 | coverage |
  |---|---|---|---|---|---|
  | popularity | 0.1255 | 0.1013 | 0.1663 | 0.5676 | 0.6 % |
  | **svd (chọn)** | **0.1992** | 0.2034 | 0.2721 | 0.7546 | 6.3 % |

- **Gate 1 (đề xuất)**: `min_precision_at_k 0.10`, không kém production về precision@k.

## Cách chạy (Windows, từ thư mục gốc)

```powershell
$env:MLFLOW_DISABLE_AGENT_HINT = "1"
.venv\Scripts\python -m mlops.data.check fraud              # kiểm tra dữ liệu
.venv\Scripts\python -m usecases.fraud.train                # train, đăng ký model tốt nhất là candidate
.venv\Scripts\python -m mlops.registry.promote fraud --stage gate1
# Lần đầu (chưa có production): bootstrap thay cho gate2 + promote
.venv\Scripts\python -m mlops.registry.promote fraud --stage bootstrap
# Các lần sau: gate2 rồi promote như churn
.venv\Scripts\python -m mlops.registry.promote fraud --stage gate2
.venv\Scripts\python -m mlops.registry.promote fraud --stage promote
# Serve nhiều use case cùng lúc
$env:SERVE_USECASES = "churn,fraud,forecast,recsys"
.venv\Scripts\python -m uvicorn mlops.serving.app:app --port 8000   # Swagger: http://localhost:8000/docs
```

Thay `fraud` bằng `forecast` hoặc `recsys`. Nếu chưa `pip install -e .` thì đặt `$env:PYTHONPATH = ".;src"`.

### Docker (đã kiểm tra 2026-12-01)

```powershell
docker compose build api
docker compose --profile train run --rm trainer sh -c "python -m usecases.fraud.train && python -m mlops.registry.promote fraud --stage gate1 && python -m mlops.registry.promote fraud --stage bootstrap"
# đặt SERVE_USECASES=churn,fraud,forecast,recsys trong .env rồi:
docker compose up -d --no-deps api
```

Đã chạy cho cả fraud, forecast, recsys trong container (Python 3.12, MLflow trên Postgres, artifact ở volume chung):
data check pass, metric khớp lần chạy local (XGBoost lệch ở chữ số thập phân thứ 3-4), Gate 1 và bootstrap đều ACCEPTED,
API trong container trả kết quả cho `/predict/churn|fraud|forecast|recsys`, `/admin/reload` nạp lại cả 4 model,
`/metrics` có `model_version_info` cho từng model.

## Thay đổi platform để thêm use case (Stage K)

Thêm use case không cần sửa code platform nữa; mỗi use case chỉ cần các file sau trong `usecases/<tên>/`:

| File | Nội dung |
|---|---|
| `config.yaml` | `task` (classification / regression / ranking), đường dẫn dữ liệu, split, model params, `selection`, `gate` |
| `schema.py` | `SCHEMA`, `FEATURE_COLUMNS`, `TARGET` |
| `data.py` | `load_data(cfg)` (đọc + làm sạch + validate, thiếu file thì báo lỗi rõ), `split_data(df, cfg)` |
| `model.py` | `build_models(cfg, y_train)` -> `{tên: estimator kiểu sklearn}` |
| `train.py` | một dòng: `train_usecase("<tên>")` |
| `serving.py` | `Request`, `Response` (pydantic), `predict(model, req, cfg, model_name, version)` |

Phần platform đã sửa cho việc này: đánh giá theo `task` và chọn model theo `selection` (`training/evaluate.py`, `runner.py`);
Gate 1 đọc luật `min_<metric>`, `max_<metric>`, `max_<metric>_drop_vs_production`, `max_<metric>_rise_vs_production`
cho mọi metric (`quality_gate.py`); Gate 2, data check và API nạp module của use case theo tên; thêm stage
`bootstrap` cho model production đầu tiên (Gate 2 cần baseline nên use case mới không thể lên production bằng Gate 2).

Grafana (2026-12-14): dashboard "MLOps - overview" có ô chọn use case; cả 4 use case có panel API (request, lỗi, độ trễ, version) và panel dự đoán (fraud/legit, phân bố xác suất, phân bố doanh số dự báo, tỷ lệ cold start của recsys).
Vẫn chỉ cho churn: prediction log, drift, recall/AUC, rollback và retrain tự động (Stage H/I).

Kiểm tra lại 2026-12-14 (train lại trên local từ dữ liệu thật): recsys và forecast trùng từng chữ số với bảng trên; fraud XGBoost PR-AUC 0.8822 (lệch nhẹ do XGBoost), recall/precision trùng. Cả 3 qua Gate 1 và bootstrap.
