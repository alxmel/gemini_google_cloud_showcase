"""FastAPI inference server with dynamic GCS/local model-version hot-reloading."""

from contextlib import asynccontextmanager
import io
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from google.cloud import storage
import joblib
import pandas as pd
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
LOCAL_MODEL_PATH = BASE_DIR / "outreach_model.joblib"
LOCAL_METADATA_PATH = BASE_DIR / "model_metadata.json"

REFRESH_TTL_SECONDS = float(os.getenv("MODEL_REFRESH_TTL_SECONDS", "1.5"))

state: dict[str, Any] = {}
_lock = threading.Lock()


def _read_registry_bytes(rel_path: str) -> bytes:
    bucket_name = os.getenv("MODEL_REGISTRY_BUCKET")
    reg_dir = os.getenv("MODEL_REGISTRY_DIR")
    if bucket_name:
        bucket = state["gcs_client"].bucket(bucket_name)
        return bucket.blob(rel_path).download_as_bytes()
    if reg_dir:
        return (Path(reg_dir) / rel_path).read_bytes()
    raise FileNotFoundError("No MODEL_REGISTRY_BUCKET or MODEL_REGISTRY_DIR configured.")


def _refresh_if_needed(force: bool = False) -> None:
    """Hot-reload model, metadata, and county profiles if active_version.json changed."""
    bucket_name = os.getenv("MODEL_REGISTRY_BUCKET")
    reg_dir = os.getenv("MODEL_REGISTRY_DIR")
    if not bucket_name and not reg_dir:
        return

    now = time.monotonic()
    if not force and (now - state.get("last_checked", 0.0)) < REFRESH_TTL_SECONDS:
        return

    with _lock:
        now = time.monotonic()
        if not force and (now - state.get("last_checked", 0.0)) < REFRESH_TTL_SECONDS:
            return

        pointer = json.loads(_read_registry_bytes("models/active_version.json").decode("utf-8"))
        target_ver = pointer["active_version"]
        target_stamp = pointer.get("updated_at", "")

        if (
            not force
            and state.get("active_version") == target_ver
            and state.get("updated_at") == target_stamp
        ):
            state["last_checked"] = now
            return

        model_bytes = _read_registry_bytes(f"models/{target_ver}/outreach_model.joblib")
        meta = json.loads(_read_registry_bytes(f"models/{target_ver}/model_metadata.json").decode("utf-8"))
        profiles = json.loads(_read_registry_bytes(f"models/{target_ver}/county_profiles.json").decode("utf-8"))
        comp_2026 = json.loads(_read_registry_bytes("models/comparison_2026.json").decode("utf-8"))

        loaded_model = joblib.load(io.BytesIO(model_bytes))
        state["model"] = loaded_model
        state["metadata"] = meta
        state["profiles"] = profiles
        state["comparison_2026"] = comp_2026
        state["feature_columns"] = list(loaded_model.feature_names_in_)
        state["active_version"] = target_ver
        state["updated_at"] = target_stamp
        state["last_checked"] = now


@asynccontextmanager
async def lifespan(_: FastAPI):
    if os.getenv("MODEL_REGISTRY_BUCKET"):
        state["gcs_client"] = storage.Client()

    if os.getenv("MODEL_REGISTRY_BUCKET") or os.getenv("MODEL_REGISTRY_DIR"):
        _refresh_if_needed(force=True)
    else:
        meta = json.loads(LOCAL_METADATA_PATH.read_text(encoding="utf-8"))
        meta.setdefault("model_version", "v1_2014_2024")
        meta.setdefault("inference_year", 2025)
        meta.setdefault("target_prediction_year", 2026)
        loaded_model = joblib.load(LOCAL_MODEL_PATH)
        state["metadata"] = meta
        state["model"] = loaded_model
        state["feature_columns"] = list(loaded_model.feature_names_in_)
        state["active_version"] = meta["model_version"]
        state["updated_at"] = "local-static"
    yield
    state.clear()


app = FastAPI(
    title="Medicare Outreach Model Inference API",
    version="2.0.0",
    lifespan=lifespan,
    telemetry={"tracing": False, "metrics": False, "logs": False},
)


class PredictRequest(BaseModel):
    instances: list[dict[str, float] | list[float]] = Field(
        ..., min_length=1, description="List of 11-feature dicts or ordered float lists."
    )


class PredictResponse(BaseModel):
    predictions: list[float]
    target_column: str
    selected_model: str
    model_version: str
    target_prediction_year: int


@app.get(os.getenv("AIP_HEALTH_ROUTE", "/health"))
def health() -> dict[str, Any]:
    _refresh_if_needed()
    metadata = state["metadata"]
    return {
        "status": "healthy",
        "model_version": state["active_version"],
        "updated_at": state.get("updated_at", ""),
        "selected_model": metadata["selected_model"],
        "training_years": metadata.get("training_years", "2014-2024"),
        "training_rows": metadata.get("training_rows", 638),
        "inference_year": metadata.get("inference_year", 2025),
        "target_prediction_year": metadata.get("target_prediction_year", 2026),
        "target_column": metadata["target_column"],
        "feature_columns": state["feature_columns"],
    }


@app.post("/reload")
def reload_model() -> dict[str, Any]:
    _refresh_if_needed(force=True)
    return health()


@app.get("/context")
def get_active_context() -> dict[str, Any]:
    _refresh_if_needed()
    if "profiles" not in state:
        raise HTTPException(status_code=404, detail="Active county_profiles bundle not configured in local-static mode.")
    return {
        "model_version": state["active_version"],
        "metadata": state["metadata"],
        "profiles": state["profiles"],
    }


@app.get("/comparison-2026")
def get_comparison_2026() -> dict[str, Any]:
    _refresh_if_needed()
    if "comparison_2026" not in state:
        raise HTTPException(status_code=404, detail="2026 comparison bundle not configured in local-static mode.")
    return state["comparison_2026"]


@app.post(os.getenv("AIP_PREDICT_ROUTE", "/predict"), response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    _refresh_if_needed()
    feature_cols: list[str] = state["feature_columns"]
    rows: list[dict[str, float]] = []

    for idx, item in enumerate(payload.instances):
        if isinstance(item, dict):
            missing = [col for col in feature_cols if col not in item]
            if missing:
                raise HTTPException(
                    status_code=422,
                    detail=f"Instance {idx} is missing required features: {missing}",
                )
            rows.append({col: float(item[col]) for col in feature_cols})
        else:
            if len(item) != len(feature_cols):
                raise HTTPException(
                    status_code=422,
                    detail=f"Instance {idx} has {len(item)} values; expected {len(feature_cols)}.",
                )
            rows.append(dict(zip(feature_cols, (float(v) for v in item), strict=True)))

    df = pd.DataFrame(rows, columns=feature_cols)
    preds = state["model"].predict(df)
    metadata = state["metadata"]

    return PredictResponse(
        predictions=[round(float(val), 4) for val in preds],
        target_column=metadata["target_column"],
        selected_model=metadata["selected_model"],
        model_version=state["active_version"],
        target_prediction_year=int(metadata.get("target_prediction_year", 2026)),
    )
