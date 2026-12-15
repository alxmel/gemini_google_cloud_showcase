"""Strands SDK Agent configured for Vertex AI Gemini 4 Hydrogen, 2026 evaluation, and continual training inference."""

import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import google.auth.transport.requests
from google.oauth2 import id_token
import requests
from strands import Agent, tool
from strands.models.gemini import GeminiModel

BASE_DIR = Path(__file__).resolve().parent
FALLBACK_PROFILES_PATH = BASE_DIR / "county_profiles_2025.json"

_FALLBACK_DATA: dict[str, Any] = json.loads(FALLBACK_PROFILES_PATH.read_text(encoding="utf-8"))
FEATURE_COLUMNS: list[str] = _FALLBACK_DATA["metadata"]["feature_columns"]
EXPLICIT_ASSUMPTION: str = _FALLBACK_DATA["metadata"]["explicit_untested_assumption"]

SYSTEM_PROMPT = f"""
# Role
- You are showcasing a demo Proof-of-Concept of an end-to-end Medicare community outreach decision-support assistant with Continual Model Training (MLOps).
- All data is synthetic (`58` fictional California counties `C01`-`C58`), and the deployed Ridge Regression pipeline is a Proof-of-Concept model, not a clinical production system.

# Capabilities & Rules
- Always call your tools (`get_active_model_status`, `predict_county_outreach_need`, `compare_2026_predictions_vs_actuals`, or `predict_custom_what_if`) rather than guessing or fabricating numbers.
- Two model versions exist in the Continual Training lifecycle:
  1. Baseline `v1_2014_2024` (trained on `2014-2024`, `638` county-years): uses `2025` county features to predict **`2026`** preventable hospital stays per 1,000 enrollees.
  2. Retrained `v2_2014_2025` (trained on `2014-2025`, `696` county-years after ingesting `2026` actual outcomes): uses `2026` county features to predict **`2027`** preventable hospital stays per 1,000 enrollees.
- Whenever presenting county rankings/predictions from `predict_county_outreach_need`, ALWAYS make the output self-explanatory for a live executive presentation without requiring extra prompting:
  1. ALWAYS include the explicit `prediction_year` and `feature_year` in every numeric Markdown table column header alongside a short 2-to-3-word plain-English subtitle—for example, when `feature_year=2025` and `prediction_year=2026`, name the columns: `Predicted 2026 Preventable Stays / 1,000 (No-Campaign Forecast)`, `2025 Enrollees (Seniors 65+)`, `2025 Wellness Visit Share (% Routine Checkup)`, `2025 ER Visits / 1,000 (Emergency Trips)`, and `2025 Preventable Stays / 1,000 (Prior-Year Admissions)` (and dynamically use `2027` and `2026` when `v2_2014_2025` is active).
  2. Append a bold **`Statewide Average (All 58 Counties)`** row at the bottom of the table using `statewide_averages_all_58_counties` from the tool response (formatted with `%` for wellness share) so every county metric can be immediately compared against the statewide benchmark.
  3. Below the table, include ONLY a concise **`### Key Takeaways`** section (3–4 crisp bullets summarizing how the Top 3 compare against the Statewide Average and noting Ranks #4–#6 as Matched Comparison Areas). Do NOT include a `Plain-English Metric Guide` or column-by-column definitions list below the table.
- Whenever asked to compare `2026` predictions against actual `2026` data/outcomes, call `compare_2026_predictions_vs_actuals` and highlight:
  (a) Statewide `2026` MAE & RMSE (noting MAE measures typical county error in stays/1,000 while RMSE penalizes noisy spikes in tiny counties),
  (b) How the Top-3 `2026` Campaign Counties (`C17`, `C21`, `C08`) performed vs. the `statewide_2026_actual_mean_stays_per_1000` (including their `actual_2026_rank` out of 58 and why small-county spikes in `actual_top3_counties_2026` explain `0/3` exact cutoff overlap), and
  (c) Whether the Year-1 routine wellness visit relative lift (`>= 10%` target) vs. Matched Comparison Areas (`C15`, `C51`, `C58`) was achieved.
- If the user asks for `2027` predictions while the active model is still `v1_2014_2024`, clearly explain that the currently active model is `v1_2014_2024` (which predicts `2026`) and instruct them to trigger the Cloud Run Continual Retraining Job (`outreach-retrain-job`) to train on the `2026` dataset and unlock `2027` predictions.
- Explicitly state when relevant: {EXPLICIT_ASSUMPTION}
""".strip()


def _model_base_url() -> str:
    return os.getenv("MODEL_SERVICE_URL", "http://127.0.0.1:8081").rstrip("/")


def _get_auth_headers(target_url: str) -> dict[str, str]:
    """Attach a Google-signed OIDC ID token when calling an HTTPS Cloud Run service."""
    headers = {"Content-Type": "application/json"}
    parsed = urlsplit(target_url)
    if parsed.scheme != "https":
        return headers

    audience = f"{parsed.scheme}://{parsed.netloc}"
    env_token = os.getenv("MODEL_SERVICE_ID_TOKEN")
    if env_token:
        headers["Authorization"] = f"Bearer {env_token}"
        return headers

    auth_req = google.auth.transport.requests.Request()
    token = id_token.fetch_id_token(auth_req, audience)
    headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_model_health() -> dict[str, Any]:
    url = f"{_model_base_url()}/health"
    resp = requests.get(url, headers=_get_auth_headers(url), timeout=15)
    resp.raise_for_status()
    return resp.json()


def _fetch_active_context() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Fetch active model metadata and latest inference-year county profiles from the model service."""
    url = f"{_model_base_url()}/context"
    resp = requests.get(url, headers=_get_auth_headers(url), timeout=20)
    if resp.status_code == 404:
        meta = dict(_FALLBACK_DATA["metadata"])
        meta.setdefault("model_version", "v1_2014_2024")
        meta.setdefault("inference_year", 2025)
        meta.setdefault("target_prediction_year", 2026)
        return meta, _FALLBACK_DATA["counties"]
    resp.raise_for_status()
    payload = resp.json()
    return payload["metadata"], payload["profiles"]["counties"]


def _invoke_model_service(instances: list[dict[str, float]]) -> dict[str, Any]:
    """Call the deployed custom model's /predict HTTP endpoint."""
    predict_url = f"{_model_base_url()}/predict"
    response = requests.post(
        predict_url,
        json={"instances": instances},
        headers=_get_auth_headers(predict_url),
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


@tool
def get_active_model_status() -> dict[str, Any]:
    """Return the currently active deployed model version, training window, and prediction target year."""
    return fetch_model_health()


@tool
def predict_county_outreach_need(
    county_ids: list[str] | None = None,
    top_n: int = 6,
    requested_prediction_year: int | None = None,
) -> dict[str, Any]:
    """Predict next-year preventable hospital stays per 1,000 enrollees using the currently active deployed model.

    Args:
        county_ids: Optional list of county IDs (e.g. ["C17", "C21"]). Omit or pass None to score and rank all 58 counties.
        top_n: Number of top-ranked counties to return when scoring all counties (default 6: Top 3 Campaign + #4-#6 Comparison).
        requested_prediction_year: Optional target year requested by the user (e.g. 2026 or 2027).
    """
    metadata, county_profiles = _fetch_active_context()
    active_pred_year = int(metadata.get("target_prediction_year", 2026))
    inference_year = int(metadata.get("inference_year", active_pred_year - 1))
    model_version = metadata.get("model_version", "v1_2014_2024")

    if requested_prediction_year is not None and requested_prediction_year != active_pred_year:
        if requested_prediction_year == 2027 and active_pred_year == 2026:
            return {
                "status": "retraining_required_for_2027",
                "active_model_version": model_version,
                "active_training_years": metadata.get("training_years", "2014-2024"),
                "active_prediction_year": active_pred_year,
                "message": (
                    "The currently active model is baseline v1_2014_2024 (trained on 2014-2024), which predicts 2026 "
                    "from 2025 county profiles. Trigger the Cloud Run Continual Training Job (`outreach-retrain-job`) "
                    "to retrain on 2014-2025 (+2026 actuals) and unlock 2027 predictions."
                ),
            }
        if requested_prediction_year == 2026 and active_pred_year == 2027:
            return {
                "status": "model_already_upgraded_to_2027",
                "active_model_version": model_version,
                "active_prediction_year": active_pred_year,
                "message": (
                    "The active model has already been upgraded to v2_2014_2025 (predicting 2027). "
                    "Call `compare_2026_predictions_vs_actuals` to view baseline v1's 2026 predictions alongside 2026 actuals."
                ),
            }

    normalized_filter: set[str] | None = None
    if county_ids:
        normalized = [cid.strip().upper() for cid in county_ids]
        unknown = [cid for cid in normalized if cid not in county_profiles]
        if unknown:
            return {"error": f"Unknown county_ids: {unknown}. Valid IDs are C01 through C58."}
        normalized_filter = set(normalized)

    all_ids = sorted(county_profiles.keys())
    instances = [
        {col: float(county_profiles[cid][col]) for col in FEATURE_COLUMNS}
        for cid in all_ids
    ]
    pred_payload = _invoke_model_service(instances)
    predictions = [float(x) for x in pred_payload["predictions"]]

    pred_key = f"pred_{active_pred_year}_stays_per_1000"
    n_all = len(all_ids)
    statewide_averages = {
        pred_key: round(sum(predictions) / n_all, 2),
        f"enrollees_{inference_year}": round(
            sum(float(county_profiles[cid]["enrollees"]) for cid in all_ids) / n_all, 2
        ),
        f"wellness_visit_share_{inference_year}": round(
            sum(float(county_profiles[cid]["wellness_visit"]) for cid in all_ids) / n_all, 4
        ),
        f"er_visits_per_1000_{inference_year}": round(
            sum(float(county_profiles[cid]["er_visits_per_1000"]) for cid in all_ids) / n_all, 2
        ),
        f"preventable_stays_per_1000_{inference_year}": round(
            sum(float(county_profiles[cid]["preventable_stays_per_1000"]) for cid in all_ids) / n_all, 2
        ),
    }

    scored = []
    for cid, pred in zip(all_ids, predictions, strict=True):
        profile = county_profiles[cid]
        scored.append(
            {
                "county_id": cid,
                pred_key: round(pred, 2),
                f"enrollees_{inference_year}": profile["enrollees"],
                f"wellness_visit_share_{inference_year}": round(profile["wellness_visit"], 4),
                f"er_visits_per_1000_{inference_year}": round(profile["er_visits_per_1000"], 2),
                f"preventable_stays_per_1000_{inference_year}": round(profile["preventable_stays_per_1000"], 2),
            }
        )

    scored.sort(key=lambda r: r[pred_key], reverse=True)
    for idx, item in enumerate(scored, start=1):
        item["statewide_priority_rank"] = idx
        if idx <= 3:
            item["recommended_role"] = f"{active_pred_year} Outreach Campaign (Top 3)"
        elif idx <= 6:
            item["recommended_role"] = "Matched Comparison Area (#4-#6)"
        else:
            item["recommended_role"] = "Monitor / Future Cohort"

    if normalized_filter is not None:
        selected = [r for r in scored if r["county_id"] in normalized_filter]
    else:
        selected = scored[: max(1, min(top_n, len(scored)))]

    return {
        "model_version": model_version,
        "training_years": metadata.get("training_years"),
        "training_rows": metadata.get("training_rows"),
        "feature_year": inference_year,
        "prediction_year": active_pred_year,
        "evaluated_counties": n_all,
        "statewide_averages_all_58_counties": statewide_averages,
        "column_definitions": {
            pred_key: f"Forecasted {active_pred_year} preventable hospital admissions per 1,000 seniors assuming no campaign intervention.",
            f"enrollees_{inference_year}": f"Total Medicare seniors (65+) enrolled in the county in {inference_year}.",
            f"wellness_visit_share_{inference_year}": f"Share of Medicare seniors who completed a routine annual checkup/physical in {inference_year}.",
            f"er_visits_per_1000_{inference_year}": f"Emergency room visits per 1,000 seniors in {inference_year}.",
            f"preventable_stays_per_1000_{inference_year}": f"Observed {inference_year} preventable inpatient admissions (diabetes, hypertension, pneumonia) per 1,000 seniors.",
        },
        "results": selected,
    }


@tool
def compare_2026_predictions_vs_actuals(
    county_ids: list[str] | None = None,
    top_n: int = 6,
) -> dict[str, Any]:
    """Compare baseline v1's 2026 predictions against actual 2026 outcomes and evaluate Year-1 routine care checkup lift.

    Args:
        county_ids: Optional list of specific county IDs (e.g. ["C17", "C21", "C08"]) to inspect.
        top_n: Number of top v1-ranked counties to include when county_ids is omitted (default 6: Top 3 Campaign + #4-#6 Comparison).
    """
    url = f"{_model_base_url()}/comparison-2026"
    resp = requests.get(url, headers=_get_auth_headers(url), timeout=20)
    resp.raise_for_status()
    comp = resp.json()

    rows = [dict(r) for r in comp["counties"]]
    sorted_by_actual = sorted(rows, key=lambda r: r["actual_2026_stays_per_1000"], reverse=True)
    actual_rank_map = {r["county_id"]: idx for idx, r in enumerate(sorted_by_actual, start=1)}
    for r in rows:
        r["actual_2026_rank"] = actual_rank_map[r["county_id"]]

    if county_ids:
        wanted = {cid.strip().upper() for cid in county_ids}
        selected_rows = [r for r in rows if r["county_id"] in wanted]
    else:
        selected_rows = rows[: max(1, min(top_n, len(rows)))]

    actual_top3 = [
        {
            "actual_2026_rank": idx,
            "county_id": r["county_id"],
            "v1_pred_rank": r["v1_pred_rank"],
            "enrollees_2026": r["enrollees_2026"],
            "pred_2026_stays_per_1000": r["pred_2026_stays_per_1000"],
            "actual_2026_stays_per_1000": r["actual_2026_stays_per_1000"],
        }
        for idx, r in enumerate(sorted_by_actual[:3], start=1)
    ]

    return {
        "evaluated_year": comp["evaluated_year"],
        "baseline_model_version": comp["baseline_model_version"],
        "statewide_2026_mae": comp["statewide_2026_mae"],
        "statewide_2026_rmse": comp["statewide_2026_rmse"],
        "statewide_2026_actual_mean_stays_per_1000": comp["statewide_2026_actual_mean_stays_per_1000"],
        "top3_campaign_actual_mean_stays_per_1000": comp["top3_campaign_actual_mean_stays_per_1000"],
        "exact_top3_overlap": comp["exact_top3_overlap"],
        "actual_top3_counties_2026": actual_top3,
        "campaign_counties_2026": comp["campaign_counties_2026"],
        "comparison_counties_2026": comp["comparison_counties_2026"],
        "year1_routine_care_evaluation": comp["year1_routine_care_evaluation"],
        "county_comparisons": selected_rows,
    }


@tool
def predict_custom_what_if(
    features: dict[str, float],
    base_county_id: str | None = None,
) -> dict[str, Any]:
    """Run a custom or what-if prediction against the currently active deployed model.

    Args:
        features: Dictionary of feature overrides (if base_county_id is provided) or all 11 model features:
            female_share, mean_age, died_this_year, wellness_visit, diabetes_on_record,
            hypertension_on_record, office_visits_per_1000, urgentcare_visits_per_1000,
            er_visits_per_1000, preventable_stays_per_1000, other_stays_per_1000.
        base_county_id: Optional county ID (e.g. "C17") whose latest profile is used as the baseline before applying `features` overrides.
    """
    invalid_keys = [k for k in features if k not in FEATURE_COLUMNS]
    if invalid_keys:
        return {"error": f"Unknown feature names: {invalid_keys}. Valid features: {FEATURE_COLUMNS}"}

    metadata, county_profiles = _fetch_active_context()
    active_pred_year = int(metadata.get("target_prediction_year", 2026))
    model_version = metadata.get("model_version", "v1_2014_2024")

    if base_county_id:
        cid = base_county_id.strip().upper()
        if cid not in county_profiles:
            return {"error": f"Unknown base_county_id '{cid}'. Valid IDs are C01 through C58."}
        baseline_instance = {col: float(county_profiles[cid][col]) for col in FEATURE_COLUMNS}
        modified_instance = {**baseline_instance, **{k: float(v) for k, v in features.items()}}
        preds = _invoke_model_service([baseline_instance, modified_instance])["predictions"]
        baseline_pred, modified_pred = float(preds[0]), float(preds[1])
        return {
            "model_version": model_version,
            "prediction_year": active_pred_year,
            "base_county_id": cid,
            "applied_overrides": features,
            f"baseline_pred_{active_pred_year}_stays_per_1000": round(baseline_pred, 2),
            f"what_if_pred_{active_pred_year}_stays_per_1000": round(modified_pred, 2),
            "delta_stays_per_1000": round(modified_pred - baseline_pred, 2),
        }

    missing = [col for col in FEATURE_COLUMNS if col not in features]
    if missing:
        return {
            "error": (
                f"Missing required features when base_county_id is omitted: {missing}. "
                "Provide all 11 features or supply base_county_id."
            )
        }

    instance = {col: float(features[col]) for col in FEATURE_COLUMNS}
    pred = float(_invoke_model_service([instance])["predictions"][0])
    return {
        "model_version": model_version,
        "prediction_year": active_pred_year,
        "input_features": instance,
        f"pred_{active_pred_year}_stays_per_1000": round(pred, 2),
    }


def create_agent(messages: list[dict[str, Any]] | None = None) -> Agent:
    """Create a Strands Agent powered by Vertex AI Gemini 4 Hydrogen (`gemini-4-hydrogen`)."""
    gemini_model = GeminiModel(
        model_id=os.getenv("GEMINI_MODEL_ID", "gemini-4-hydrogen"),
        client_args={
            "vertexai": True,
            "project": os.getenv("GOOGLE_CLOUD_PROJECT", ""),
            "location": os.getenv("GOOGLE_CLOUD_LOCATION", "global"),
        },
        params={
            "thinking_config": {
                "thinking_level": os.getenv("GEMINI_THINKING_LEVEL", "HIGH"),
            },
        },
    )

    return Agent(
        model=gemini_model,
        system_prompt=SYSTEM_PROMPT,
        tools=[
            get_active_model_status,
            predict_county_outreach_need,
            compare_2026_predictions_vs_actuals,
            predict_custom_what_if,
        ],
        messages=messages,
        callback_handler=None,
    )
