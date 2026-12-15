"""Continual Training (CT) and Demo Reset Pipeline for the Medicare Outreach Model.

Modes:
  --mode=retrain   (default) Ingests 2014-2025 + new 2026 person-year data, evaluates 2026 actuals vs. v1,
                   retrains RidgeCV on 2014-2025 (696 rows), publishes v2_2014_2025, and switches active_version.
  --mode=reset     Switches active_version back to immutable baseline v1_2014_2024 (and removes v2_2014_2025
                   artifacts so the next live presentation run trains and writes v2 fresh).
  --mode=bootstrap Initializes v1_2014_2024, comparison_2026.json, and active_version=v1_2014_2024.
"""

import argparse
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
from typing import Any

from google.cloud import storage
import joblib
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "female_share",
    "mean_age",
    "died_this_year",
    "wellness_visit",
    "diabetes_on_record",
    "hypertension_on_record",
    "office_visits_per_1000",
    "urgentcare_visits_per_1000",
    "er_visits_per_1000",
    "preventable_stays_per_1000",
    "other_stays_per_1000",
]

EXPLICIT_ASSUMPTION = (
    "Outreach assumes information can shift shared community stigma around seeing a doctor; "
    "this causal assumption cannot be tested from observational/synthetic records alone."
)

V1_VERSION = "v1_2014_2024"
V2_VERSION = "v2_2014_2025"


class ArtifactStore:
    """Unified storage adapter supporting both GCS buckets (production) and local directories (testing)."""

    def __init__(self, bucket_name: str | None = None, local_dir: Path | None = None) -> None:
        self.bucket_name = bucket_name
        self.local_dir = local_dir
        self._bucket = storage.Client().bucket(bucket_name) if bucket_name else None

    def read_bytes(self, rel_path: str) -> bytes:
        if self._bucket is not None:
            return self._bucket.blob(rel_path).download_as_bytes()
        assert self.local_dir is not None
        return (self.local_dir / rel_path).read_bytes()

    def write_bytes(self, rel_path: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        if self._bucket is not None:
            self._bucket.blob(rel_path).upload_from_string(data, content_type=content_type)
            return
        assert self.local_dir is not None
        target = self.local_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def write_json(self, rel_path: str, payload: dict[str, Any]) -> None:
        self.write_bytes(rel_path, json.dumps(payload, indent=2).encode("utf-8"), content_type="application/json")

    def read_json(self, rel_path: str) -> dict[str, Any]:
        return json.loads(self.read_bytes(rel_path).decode("utf-8"))

    def delete_prefix(self, prefix: str) -> int:
        deleted = 0
        if self._bucket is not None:
            for blob in list(self._bucket.list_blobs(prefix=prefix)):
                blob.delete()
                deleted += 1
            return deleted
        assert self.local_dir is not None
        target = self.local_dir / prefix
        if target.exists():
            for f in sorted(target.rglob("*"), reverse=True):
                if f.is_file():
                    f.unlink()
                    deleted += 1
                elif f.is_dir():
                    f.rmdir()
            if target.exists():
                target.rmdir()
        return deleted


def aggregate_county_years(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate person-year records to (county_id, year) profiles and align Year Y+1 target."""
    encoded = df.copy()
    encoded["sex_F"] = (encoded["sex"] == "F").astype(float)

    county_df = encoded.groupby(["county_id", "year"], as_index=False).agg(
        enrollees=("patient_id", "count"),
        female_share=("sex_F", "mean"),
        mean_age=("age", "mean"),
        died_this_year=("died_this_year", "mean"),
        wellness_visit=("wellness_visit", "mean"),
        diabetes_on_record=("diabetes_on_record", "mean"),
        hypertension_on_record=("hypertension_on_record", "mean"),
        office_visits=("office_visits", "sum"),
        urgentcare_visits=("urgentcare_visits", "sum"),
        er_visits=("er_visits", "sum"),
        preventable_stays=("preventable_stays", "sum"),
        other_stays=("other_stays", "sum"),
    )
    count_cols = ["office_visits", "urgentcare_visits", "er_visits", "preventable_stays", "other_stays"]
    for col in count_cols:
        county_df[f"{col}_per_1000"] = 1000.0 * county_df[col] / county_df["enrollees"]
    county_df = county_df.drop(columns=count_cols)
    county_df = county_df.sort_values(["county_id", "year"]).reset_index(drop=True)
    county_df["target_stays_per_1000"] = county_df.groupby("county_id")["preventable_stays_per_1000"].shift(-1)
    return county_df


def serialize_profiles(county_df: pd.DataFrame, year: int) -> dict[str, dict[str, Any]]:
    sub = county_df[county_df["year"] == year].sort_values("county_id")
    counties: dict[str, dict[str, Any]] = {}
    for row in sub.drop(columns=["target_stays_per_1000"], errors="ignore").to_dict(orient="records"):
        cid = row.pop("county_id")
        counties[cid] = {
            k: (int(v) if k in ("year", "enrollees") else round(float(v), 6))
            for k, v in row.items()
        }
    return counties


def train_ridge_pipeline(modeling_df: pd.DataFrame) -> tuple[Pipeline, float, float, float]:
    """Chronological validation/test check + full refit matching Phase 2 methodology."""
    max_label_year = int(modeling_df["year"].max())
    holdout_df = modeling_df[modeling_df["year"] == max_label_year]
    hist_df = modeling_df[modeling_df["year"] < max_label_year]

    eval_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("regressor", RidgeCV(alphas=[0.1, 1.0, 10.0, 50.0, 100.0])),
        ]
    )
    eval_pipe.fit(hist_df[FEATURE_COLUMNS], hist_df["target_stays_per_1000"])
    holdout_preds = eval_pipe.predict(holdout_df[FEATURE_COLUMNS])
    holdout_mae = float(mean_absolute_error(holdout_df["target_stays_per_1000"], holdout_preds))
    holdout_rmse = float(root_mean_squared_error(holdout_df["target_stays_per_1000"], holdout_preds))

    final_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("regressor", RidgeCV(alphas=[0.1, 1.0, 10.0, 50.0, 100.0])),
        ]
    )
    final_pipe.fit(modeling_df[FEATURE_COLUMNS], modeling_df["target_stays_per_1000"])
    chosen_alpha = float(final_pipe.named_steps["regressor"].alpha_)
    return final_pipe, holdout_mae, holdout_rmse, chosen_alpha


def build_2026_comparison(county_all: pd.DataFrame, v1_pipe: Pipeline) -> dict[str, Any]:
    """Compare v1's 2026 predictions (from 2025 profiles) against actual 2026 outcomes."""
    c25 = county_all[county_all["year"] == 2025].sort_values("county_id").copy()
    c26 = county_all[county_all["year"] == 2026].sort_values("county_id").copy()

    c25["pred_2026_stays_per_1000"] = v1_pipe.predict(c25[FEATURE_COLUMNS])
    c25["actual_2026_stays_per_1000"] = c25["target_stays_per_1000"]
    c25["signed_error"] = c25["actual_2026_stays_per_1000"] - c25["pred_2026_stays_per_1000"]
    c25["abs_error"] = c25["signed_error"].abs()

    merged = c25.merge(
        c26[["county_id", "enrollees", "wellness_visit", "er_visits_per_1000"]].rename(
            columns={
                "enrollees": "enrollees_2026",
                "wellness_visit": "wellness_visit_2026",
                "er_visits_per_1000": "er_visits_per_1000_2026",
            }
        ),
        on="county_id",
    ).sort_values("pred_2026_stays_per_1000", ascending=False).reset_index(drop=True)

    mae_2026 = float(mean_absolute_error(merged["actual_2026_stays_per_1000"], merged["pred_2026_stays_per_1000"]))
    rmse_2026 = float(root_mean_squared_error(merged["actual_2026_stays_per_1000"], merged["pred_2026_stays_per_1000"]))
    statewide_mean_2026 = float(merged["actual_2026_stays_per_1000"].mean())

    pred_top3 = set(merged.head(3)["county_id"])
    actual_top3 = set(merged.sort_values("actual_2026_stays_per_1000", ascending=False).head(3)["county_id"])

    camp_df = merged.iloc[:3]
    comp_df = merged.iloc[3:6]
    camp_wellness_2026 = float(camp_df["wellness_visit_2026"].mean())
    comp_wellness_2026 = float(comp_df["wellness_visit_2026"].mean())
    rel_wellness_lift_pct = float((camp_wellness_2026 / comp_wellness_2026 - 1.0) * 100.0)

    county_rows = []
    for idx, row in merged.iterrows():
        rank = int(idx) + 1
        role = (
            "2026 Outreach Campaign (Top 3)"
            if rank <= 3
            else ("Matched Comparison Area (#4-#6)" if rank <= 6 else "Monitor / Other")
        )
        county_rows.append(
            {
                "v1_pred_rank": rank,
                "county_id": row["county_id"],
                "cohort_role_2026": role,
                "pred_2026_stays_per_1000": round(float(row["pred_2026_stays_per_1000"]), 2),
                "actual_2026_stays_per_1000": round(float(row["actual_2026_stays_per_1000"]), 2),
                "abs_error": round(float(row["abs_error"]), 2),
                "wellness_visit_2025": round(float(row["wellness_visit"]), 4),
                "wellness_visit_2026": round(float(row["wellness_visit_2026"]), 4),
                "enrollees_2026": int(row["enrollees_2026"]),
            }
        )

    return {
        "evaluated_year": 2026,
        "baseline_model_version": V1_VERSION,
        "statewide_2026_mae": round(mae_2026, 4),
        "statewide_2026_rmse": round(rmse_2026, 4),
        "statewide_2026_actual_mean_stays_per_1000": round(statewide_mean_2026, 2),
        "top3_campaign_actual_mean_stays_per_1000": round(float(camp_df["actual_2026_stays_per_1000"].mean()), 2),
        "exact_top3_overlap": f"{len(pred_top3 & actual_top3)}/3",
        "campaign_counties_2026": list(camp_df["county_id"]),
        "comparison_counties_2026": list(comp_df["county_id"]),
        "year1_routine_care_evaluation": {
            "campaign_2026_wellness_share": round(camp_wellness_2026, 4),
            "comparison_2026_wellness_share": round(comp_wellness_2026, 4),
            "relative_lift_percent": round(rel_wellness_lift_pct, 2),
            "target_relative_lift_percent": 10.0,
            "met_year1_goal": rel_wellness_lift_pct >= 10.0,
        },
        "counties": county_rows,
    }


def dump_pipeline_bytes(pipe: Pipeline) -> bytes:
    buf = io.BytesIO()
    joblib.dump(pipe, buf)
    return buf.getvalue()


def run_pipeline(mode: str, store: ArtifactStore) -> dict[str, Any]:
    now_iso = datetime.now(timezone.utc).isoformat()

    if mode == "reset":
        removed = store.delete_prefix(f"models/{V2_VERSION}/")
        pointer = {
            "active_version": V1_VERSION,
            "updated_at": now_iso,
            "last_action": "reset_to_baseline_v1",
        }
        store.write_json("models/active_version.json", pointer)
        print(f"[RESET COMPLETE] Active model restored to {V1_VERSION} (removed {removed} v2 objects).")
        return pointer

    base_df = pd.read_csv(io.BytesIO(store.read_bytes("data/outreach_person_year.csv")))
    new_2026_df = pd.read_csv(io.BytesIO(store.read_bytes("data/outreach_2026_person_year.csv")))

    if mode == "bootstrap":
        county_base = aggregate_county_years(base_df)
        modeling_v1 = county_base[county_base["year"] < 2025].copy()
        v1_pipe, test_2024_mae, test_2024_rmse, alpha_v1 = train_ridge_pipeline(modeling_v1)

        v1_meta = {
            "model_version": V1_VERSION,
            "selected_model": "2. Ridge Regression (L2)",
            "ridge_alpha": alpha_v1,
            "training_rows": int(len(modeling_v1)),
            "training_years": "2014-2024",
            "inference_year": 2025,
            "target_prediction_year": 2026,
            "target_column": "target_stays_per_1000",
            "feature_columns": FEATURE_COLUMNS,
            "validation_mae": 7.115,
            "latest_holdout_year": 2024,
            "latest_holdout_mae": round(test_2024_mae, 4),
            "latest_holdout_rmse": round(test_2024_rmse, 4),
            "trained_at": now_iso,
            "explicit_untested_assumption": EXPLICIT_ASSUMPTION,
        }
        v1_profiles = {
            "metadata": v1_meta,
            "year": 2025,
            "target_prediction_year": 2026,
            "counties": serialize_profiles(county_base, year=2025),
        }
        store.write_bytes(f"models/{V1_VERSION}/outreach_model.joblib", dump_pipeline_bytes(v1_pipe))
        store.write_json(f"models/{V1_VERSION}/model_metadata.json", v1_meta)
        store.write_json(f"models/{V1_VERSION}/county_profiles.json", v1_profiles)

        county_all = aggregate_county_years(pd.concat([base_df, new_2026_df], ignore_index=True))
        comp_2026 = build_2026_comparison(county_all, v1_pipe)
        store.write_json("models/comparison_2026.json", comp_2026)

        pointer = {
            "active_version": V1_VERSION,
            "updated_at": now_iso,
            "last_action": "bootstrap_baseline_v1",
        }
        store.write_json("models/active_version.json", pointer)
        print(f"[BOOTSTRAP COMPLETE] Published {V1_VERSION} and comparison_2026.json.")
        return pointer

    if mode == "retrain":
        v1_pipe = joblib.load(io.BytesIO(store.read_bytes(f"models/{V1_VERSION}/outreach_model.joblib")))
        combined_df = pd.concat([base_df, new_2026_df], ignore_index=True)
        county_all = aggregate_county_years(combined_df)

        comp_2026 = build_2026_comparison(county_all, v1_pipe)
        store.write_json("models/comparison_2026.json", comp_2026)

        modeling_v2 = county_all[county_all["year"] < 2026].copy()
        v2_pipe, holdout_2025_mae, holdout_2025_rmse, alpha_v2 = train_ridge_pipeline(modeling_v2)

        v2_meta = {
            "model_version": V2_VERSION,
            "selected_model": "2. Ridge Regression (L2) — Continually Retrained (+2026 Data)",
            "ridge_alpha": alpha_v2,
            "training_rows": int(len(modeling_v2)),
            "training_years": "2014-2025",
            "inference_year": 2026,
            "target_prediction_year": 2027,
            "target_column": "target_stays_per_1000",
            "feature_columns": FEATURE_COLUMNS,
            "latest_holdout_year": 2025,
            "latest_holdout_mae": round(holdout_2025_mae, 4),
            "latest_holdout_rmse": round(holdout_2025_rmse, 4),
            "trained_at": now_iso,
            "explicit_untested_assumption": EXPLICIT_ASSUMPTION,
        }
        v2_profiles = {
            "metadata": v2_meta,
            "year": 2026,
            "target_prediction_year": 2027,
            "counties": serialize_profiles(county_all, year=2026),
        }
        store.write_bytes(f"models/{V2_VERSION}/outreach_model.joblib", dump_pipeline_bytes(v2_pipe))
        store.write_json(f"models/{V2_VERSION}/model_metadata.json", v2_meta)
        store.write_json(f"models/{V2_VERSION}/county_profiles.json", v2_profiles)

        pointer = {
            "active_version": V2_VERSION,
            "updated_at": now_iso,
            "last_action": "continual_retrain_v2",
        }
        store.write_json("models/active_version.json", pointer)
        print(
            f"[RETRAIN COMPLETE] Promoted {V2_VERSION} "
            f"(rows={len(modeling_v2)}, 2025->2026 MAE={holdout_2025_mae:.4f}, alpha={alpha_v2})."
        )
        return pointer

    raise ValueError(f"Unsupported mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Continual Training & Reset Pipeline")
    parser.add_argument(
        "--mode",
        choices=["retrain", "reset", "bootstrap"],
        default=os.getenv("PIPELINE_MODE", "retrain"),
    )
    parser.add_argument("--bucket", default=os.getenv("MODEL_REGISTRY_BUCKET"))
    parser.add_argument("--local-dir", default=os.getenv("MODEL_REGISTRY_DIR"))
    args = parser.parse_args()

    if not args.bucket and not args.local_dir:
        raise SystemExit("Specify either --bucket / MODEL_REGISTRY_BUCKET or --local-dir / MODEL_REGISTRY_DIR.")

    store = ArtifactStore(
        bucket_name=args.bucket or None,
        local_dir=Path(args.local_dir) if args.local_dir else None,
    )
    run_pipeline(args.mode, store)


if __name__ == "__main__":
    main()

