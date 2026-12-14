"""Recsys serving adapter: POST /predict/recsys -> top-k movies the user has not rated yet."""
from pydantic import BaseModel, ConfigDict, Field

from mlops.serving.metrics import Observation

SUMMARY = "Recommend movies for a user"


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {"user_id": 1, "k": 10}})

    user_id: int = Field(ge=1, description="MovieLens userId; unknown users get the most-liked movies")
    k: int = Field(default=10, ge=1, le=50, description="Number of recommendations")


class Recommendation(BaseModel):
    movie_id: int
    title: str | None
    score: float


class Response(BaseModel):
    user_id: int
    known_user: bool = Field(description="False = cold start: popularity fallback")
    recommendations: list[Recommendation]
    model_name: str
    model_version: str


def predict(model, req: Request, cfg: dict, model_name: str, version: str) -> Response:
    recs = model.recommend_one(req.user_id, req.k)
    return Response(
        user_id=req.user_id,
        known_user=req.user_id in model.user_index_,
        recommendations=[Recommendation(movie_id=m, title=model.title(m), score=s) for m, s in recs],
        model_name=model_name,
        model_version=version,
    )


def summarize(resp: Response) -> Observation:
    """Per-use-case Grafana metrics: known user vs cold start (popularity fallback)."""
    return Observation(label="known_user" if resp.known_user else "cold_start")
