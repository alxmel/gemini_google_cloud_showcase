"""Deterministic synthetic 2026 person-year generator calibrated to 2014-2025 empirical transitions."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 2027
CAMPAIGN_2026_COUNTIES = {"C17", "C21", "C08"}


def generate_2026_dataset(
    base_csv: Path = Path("data/outreach_person_year.csv"),
    out_csv: Path = Path("data/outreach_2026_person_year.csv"),
    out_dict: Path = Path("data/outreach_2026_person_year_dictionary.json"),
) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(base_csv)

    # Estimate lasting county-level multipliers from 2014-2025 history
    overall_stay_mean = df["preventable_stays"].mean()
    overall_er_mean = df["er_visits"].mean()
    overall_well_mean = df["wellness_visit"].mean()

    county_stats = df.groupby("county_id").agg(
        stay_mult=("preventable_stays", lambda s: float(s.mean() / overall_stay_mean)),
        er_mult=("er_visits", lambda s: float(s.mean() / overall_er_mean)),
        well_base=("wellness_visit", "mean"),
    )

    df25 = df[df["year"] == 2025].copy()
    survivors = df25[df25["died_this_year"] == 0].copy()
    survivors["year"] = 2026
    survivors["age"] = (survivors["age"] + 1).clip(upper=111)

    # New 65-year-old Medicare entrants replacing 2025 deaths (~2,810 entrants)
    n_new = int(df25["died_this_year"].sum())
    max_pid_num = int(df["patient_id"].str.slice(1).astype(int).max())
    sampled_comms = rng.choice(
        df25["community_id"].to_numpy(), size=n_new, replace=True
    )
    comm_to_county = (
        df25[["community_id", "county_id"]]
        .drop_duplicates()
        .set_index("community_id")["county_id"]
        .to_dict()
    )
    female_prob = float((df25["sex"] == "F").mean())

    new_entrants = pd.DataFrame(
        {
            "patient_id": [f"P{max_pid_num + i + 1:06d}" for i in range(n_new)],
            "year": 2026,
            "county_id": [comm_to_county[c] for c in sampled_comms],
            "community_id": sampled_comms,
            "sex": np.where(rng.random(n_new) < female_prob, "F", "M"),
            "age": 65,
            "died_this_year": 0,
            "wellness_visit": (rng.random(n_new) < overall_well_mean).astype(int),
            "office_visits": 1,
            "urgentcare_visits": 0,
            "er_visits": 0,
            "preventable_stays": 0,
            "other_stays": 0,
            "diabetes_on_record": (rng.random(n_new) < 0.16).astype(int),
            "hypertension_on_record": (rng.random(n_new) < 0.44).astype(int),
        }
    )

    # Combine 2025 survivors (holding 2025 lagged habits in memory) + new entrants
    prev = pd.concat([survivors, new_entrants], ignore_index=True)
    n = len(prev)

    c_stay_mult = prev["county_id"].map(county_stats["stay_mult"]).to_numpy()
    c_er_mult = prev["county_id"].map(county_stats["er_mult"]).to_numpy()
    c_well_base = prev["county_id"].map(county_stats["well_base"]).to_numpy()
    is_campaign = prev["county_id"].isin(CAMPAIGN_2026_COUNTIES).to_numpy()

    # 1. Mortality in 2026 (increases with age)
    death_prob = np.clip(0.012 + 0.0029 * np.maximum(0, prev["age"].to_numpy() - 65), 0.01, 0.35)
    died_2026 = (rng.random(n) < death_prob).astype(int)

    # 2. Routine care (wellness_visit) in 2026: habit persistence + county baseline + Year-1 campaign lift
    prev_well = prev["wellness_visit"].to_numpy()
    base_well_prob = np.where(prev_well == 1, 0.56 + 0.28 * c_well_base, 0.34 + 0.34 * c_well_base)
    # Apply ~18% relative Year-1 checkup lift in 2026 Campaign Counties (C17, C21, C08)
    well_prob = np.clip(np.where(is_campaign, base_well_prob * 1.18, base_well_prob), 0.15, 0.93)
    wellness_2026 = (rng.random(n) < well_prob).astype(int)

    # 3. Preventable stays in 2026: driven by 2025 skipped checkup, chronic disease, age, and county quirk
    prev_diab = prev["diabetes_on_record"].to_numpy()
    prev_hyp = prev["hypertension_on_record"].to_numpy()
    stay_lambda = (
        np.where(
            prev_well == 0,
            np.where(prev_diab == 1, 0.088, 0.036),
            np.where(prev_diab == 1, 0.031, 0.015),
        )
        * np.where(prev_hyp == 1, 1.18, 0.92)
        * (1.0 + 0.012 * np.maximum(0, prev["age"].to_numpy() - 75))
        * (0.45 + 0.55 * c_stay_mult)
    )
    preventable_stays_2026 = np.clip(rng.poisson(stay_lambda), 0, 3)

    # 4. ER, Urgent Care, Office Visits, and Non-Preventable Hospital Stays in 2026
    er_lambda = (
        0.27
        * c_er_mult
        * np.where(wellness_2026 == 0, 1.22, 0.92)
        * np.where(prev_diab == 1, 1.25, 1.0)
    )
    er_extra = rng.poisson(er_lambda)
    er_visits_2026 = np.clip(er_extra + preventable_stays_2026, 0, 5)

    uc_lambda = np.where(wellness_2026 == 1, 0.20, 0.16)
    urgentcare_2026 = np.clip(rng.poisson(uc_lambda), 0, 4)

    office_lambda = (
        0.75
        + 0.65 * wellness_2026
        + 0.35 * prev_diab
        + 0.25 * prev_hyp
    )
    office_2026 = np.clip(rng.poisson(office_lambda), 0, 10)

    other_stays_lambda = 0.045 + 0.0018 * np.maximum(0, prev["age"].to_numpy() - 70)
    other_stays_2026 = np.clip(rng.poisson(other_stays_lambda), 0, 3)

    # 5. Recorded diagnoses in 2026 (Ascertainment Bias: new diagnoses require >=1 care visit)
    had_any_visit = (wellness_2026 + office_2026 + urgentcare_2026 + er_visits_2026) > 0
    new_diab = (prev_diab == 0) & had_any_visit & (rng.random(n) < 0.012)
    new_hyp = (prev_hyp == 0) & had_any_visit & (rng.random(n) < 0.032)

    diab_2026 = np.where((prev_diab == 1) | new_diab, 1, 0)
    hyp_2026 = np.where((prev_hyp == 1) | new_hyp, 1, 0)

    out_df = pd.DataFrame(
        {
            "patient_id": prev["patient_id"],
            "year": 2026,
            "county_id": prev["county_id"],
            "community_id": prev["community_id"],
            "sex": prev["sex"],
            "age": prev["age"].astype(int),
            "died_this_year": died_2026.astype(int),
            "wellness_visit": wellness_2026.astype(int),
            "office_visits": office_2026.astype(int),
            "urgentcare_visits": urgentcare_2026.astype(int),
            "er_visits": er_visits_2026.astype(int),
            "preventable_stays": preventable_stays_2026.astype(int),
            "other_stays": other_stays_2026.astype(int),
            "diabetes_on_record": diab_2026.astype(int),
            "hypertension_on_record": hyp_2026.astype(int),
        }
    ).sort_values(["patient_id"]).reset_index(drop=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)

    dict_payload = {
        "dataset": out_csv.name,
        "title": "Synthetic 2026 Medicare outreach data for continual model training & 2027 inference",
        "synthetic": True,
        "year": 2026,
        "rows": int(len(out_df)),
        "columns": int(out_df.shape[1]),
        "seed": SEED,
        "base_dataset": base_csv.name,
        "designed_2026_behaviors": [
            "All 2025 surviving enrollees carry forward into 2026 (age + 1), joined by new 65-year-old entrants.",
            "2026 preventable hospital stays reflect 2025 skipped wellness visits, chronic conditions, age, and county fixed effects.",
            "Simulated 2026 outreach campaign in Top-3 predicted counties (C17, C21, C08) lifts 2026 routine wellness checkups by >10% relative vs. matched comparison areas.",
            "Recorded diabetes and hypertension diagnoses remain subject to ascertainment bias (new diagnoses require at least one clinical encounter).",
        ],
    }
    out_dict.write_text(json.dumps(dict_payload, indent=2), encoding="utf-8")
    return out_df


if __name__ == "__main__":
    generated = generate_2026_dataset()
    print(f"Generated {len(generated):,} rows for year 2026 -> data/outreach_2026_person_year.csv")
