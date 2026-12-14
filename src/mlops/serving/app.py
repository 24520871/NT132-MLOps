"""FastAPI service. Run:  uvicorn mlops.serving.app:app --port 8000   (docs at /docs)

Serves one or more use cases. Each served use case gets `POST /predict/<usecase>` and
`GET /ready/<usecase>`; its request/response schema and prediction logic live in
`usecases/<usecase>/serving.py`. Which use cases are served: env `SERVE_USECASES`
(comma list, e.g. `churn,fraud,forecast,recsys`), default `churn` only. The first one listed is
the primary use case reported by `GET /ready`.

Monitoring hooks (prediction log enabled): an optional `X-Request-ID` header on a prediction is stored in
the log, and `POST /feedback/<usecase>` later records the real outcome for that id, so the monitor can
compute recall on served traffic (delayed ground truth).
"""
import hmac
import importlib
import inspect
import logging
import os
import time
from dataclasses import dataclass
from types import ModuleType

from fastapi import FastAPI, Header, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST

from mlops.config import load_config
from mlops.serving.metrics import UNMATCHED, Metrics
from mlops.serving.prediction_log import PredictionLog
from mlops.serving.router import ModelRouter, ModelUnavailable
from mlops.serving.schemas import FeedbackRequest

log = logging.getLogger(__name__)

SERVE_ENV = "SERVE_USECASES"


@dataclass
class Service:
    name: str
    cfg: dict
    router: ModelRouter
    adapter: ModuleType  # usecases.<name>.serving


def served_usecases(default: str, usecases: list[str] | None = None) -> list[str]:
    if usecases:
        return list(usecases)
    names = [n.strip() for n in os.getenv(SERVE_ENV, "").split(",") if n.strip()]
    return names or [default]


def _check_admin_token(token: str | None) -> None:
    expected = os.getenv("ADMIN_TOKEN")  # unset/empty = open (local use); set it when the port is reachable
    if expected and not hmac.compare_digest((token or "").encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Missing or wrong X-Admin-Token.")


def _model_or_503(svc: Service):
    try:
        return svc.router.get()
    except ModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _add_predict_route(
    app: FastAPI, svc: Service, metrics: Metrics, prediction_log: PredictionLog | None
) -> None:
    adapter = svc.adapter
    observe = getattr(adapter, "observe", None)  # optional: feeds the churn_* metrics + drift log
    summarize = getattr(adapter, "summarize", None)  # optional: per-use-case metrics for Grafana

    def predict(req, x_request_id=None):
        model, version = _model_or_503(svc)
        try:
            resp = adapter.predict(model, req, svc.cfg, svc.router.model_name, version)
        except HTTPException:
            raise
        except Exception as exc:
            log.exception("prediction failed for %s", svc.name)
            raise HTTPException(status_code=500, detail="Prediction failed; see server logs.") from exc
        metrics.set_model(svc.router.model_name, version)
        if summarize is not None:
            metrics.observe_usecase(svc.name, summarize(resp))
        if observe is not None:
            label, probability, prediction = observe(resp)
            metrics.observe_prediction(label, probability)
            if prediction_log:
                prediction_log.record(
                    req.model_dump(), probability, prediction, svc.router.model_name, version, x_request_id
                )
        return resp

    # FastAPI reads the request body model from the signature; it differs per use case.
    predict.__signature__ = inspect.Signature(
        [
            inspect.Parameter("req", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=adapter.Request),
            inspect.Parameter(
                "x_request_id",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=Header(
                    default=None,
                    max_length=128,
                    description="Optional id; send the real outcome later to POST /feedback/<usecase>",
                ),
                annotation=str | None,
            ),
        ],
        return_annotation=adapter.Response,
    )
    predict.__name__ = f"predict_{svc.name}"
    app.post(
        f"/predict/{svc.name}",
        response_model=adapter.Response,
        summary=getattr(adapter, "SUMMARY", f"Predict ({svc.name})"),
        tags=[svc.name],
    )(predict)


def create_app(
    router: ModelRouter | None = None,
    cfg: dict | None = None,
    prediction_log: PredictionLog | None = None,
    usecases: list[str] | None = None,
) -> FastAPI:
    """`router`/`cfg` (optional) apply to the use case named in `cfg`; others use their own config."""
    cfg = cfg or load_config("churn")
    names = served_usecases(cfg["name"], usecases)
    services: dict[str, Service] = {}
    for name in names:
        svc_cfg = cfg if name == cfg["name"] else load_config(name)
        svc_router = router if router is not None and name == cfg["name"] else ModelRouter(svc_cfg["model_name"])
        adapter = importlib.import_module(f"usecases.{name}.serving")
        services[name] = Service(name, svc_cfg, svc_router, adapter)
    primary = services[names[0]]

    prediction_log = prediction_log or PredictionLog.from_env()  # None = logging disabled
    metrics = Metrics()
    app = FastAPI(
        title="NT132 MLOps API",
        description="Predictions from each use case's current production model in the MLflow registry. "
        f"Served use cases: {', '.join(names)}.",
    )

    @app.middleware("http")
    async def record_metrics(request: Request, call_next):
        start = time.perf_counter()
        status = 500  # an unhandled exception surfaces as a 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            endpoint = route.path if route is not None else UNMATCHED
            if endpoint != "/metrics":
                metrics.observe_request(endpoint, status, time.perf_counter() - start)

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        return Response(metrics.render(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/health", summary="Liveness: the process is up")
    def health() -> dict:
        return {"status": "ok"}

    def _ready(svc: Service) -> dict:
        _, version = _model_or_503(svc)
        metrics.set_model(svc.router.model_name, version)
        return {"status": "ready", "model_name": svc.router.model_name, "model_version": version}

    @app.get("/ready", summary="Readiness: the primary use case's production model is loadable")
    def ready() -> dict:
        return _ready(primary)

    @app.get("/ready/{usecase}", summary="Readiness of one served use case")
    def ready_usecase(usecase: str) -> dict:
        if usecase not in services:
            raise HTTPException(status_code=404, detail=f"Use case '{usecase}' is not served; served: {names}")
        return _ready(services[usecase])

    @app.post("/admin/reload", summary="Re-check the production aliases now (called after promote/rollback)")
    def admin_reload(x_admin_token: str | None = Header(default=None)) -> dict:
        _check_admin_token(x_admin_token)
        others: dict[str, str] = {}
        for name, svc in services.items():
            if svc is primary:
                continue
            try:
                others[name] = svc.router.reload()[1]
                metrics.set_model(svc.router.model_name, others[name])
            except ModelUnavailable as exc:
                others[name] = f"unavailable: {exc}"
        try:
            _, version = primary.router.reload()
        except ModelUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        metrics.set_model(primary.router.model_name, version)
        body = {"status": "reloaded", "model_name": primary.router.model_name, "model_version": version}
        if others:
            body["usecases"] = others
        return body

    @app.post(
        "/feedback/{usecase}",
        summary="Record the real outcome of an earlier prediction (matched by its X-Request-ID)",
    )
    def feedback(usecase: str, body: FeedbackRequest, x_admin_token: str | None = Header(default=None)) -> dict:
        _check_admin_token(x_admin_token)
        if usecase not in services:
            raise HTTPException(status_code=404, detail=f"Use case '{usecase}' is not served; served: {names}")
        if prediction_log is None:
            raise HTTPException(status_code=503, detail="Prediction logging is disabled (PREDICTION_LOG_PATH unset).")
        if not prediction_log.record_ground_truth(services[usecase].router.model_name, body.request_id, body.actual):
            raise HTTPException(status_code=500, detail="Could not store the label; see server logs.")
        return {"status": "recorded", "request_id": body.request_id}

    for svc in services.values():
        _add_predict_route(app, svc, metrics, prediction_log)

    return app


app = create_app()
