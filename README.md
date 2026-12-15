# Medicare Community Outreach Prioritization — End-to-End ML, Grounded AI Agent & MLOps Showcase

An end-to-end **Machine Learning Engineering, Agentic AI, and Serverless MLOps** reference implementation built on Google Cloud Platform. Starting from `720,878` synthetic person-year Medicare records (`2014–2025`), this project frames a leak-free temporal regression problem to prioritize high-need counties for preventive health outreach, audits the model for subgroup equity and spatial aggregation bias (MAUP), deploys it behind a zero-trust serverless microservice mesh, connects it to a grounded Vertex AI Gemini decision-support agent, and automates **MLOps Level 1 Continuous Training (CT)** with zero-downtime hot-reloading and atomic rollback.

> [!NOTE]
> **Synthetic Data & Proof-of-Concept Scope:** All datasets (`58` fictional California counties `C01`–`C58`, `250` local communities, `2014–2026`) are synthetically generated for portfolio and methodology demonstration. Nothing in this repository describes real individuals or real counties, and the model is a decision-support proof-of-concept rather than a clinical production system.

## Navigation

- [Problem Statement & ML Framing](#problem-statement--ml-framing)
- [System Architecture & Security](#system-architecture--security)
- [ML Methodology, Benchmarks & Evaluation](#ml-methodology-benchmarks--evaluation)
- [Continual Training Lifecycle (MLOps Level 1)](#continual-training-lifecycle-mlops-level-1)
- [Grounded AI Agent Capabilities](#grounded-ai-agent-capabilities)
- [Responsible AI, Limitations & Caveats](#responsible-ai-limitations--caveats)
- [Repository Structure](#repository-structure)
- [Getting Started (Local & Cloud Run)](#getting-started-local--cloud-run)
- [AI-Assisted Development Workflow & Context Engineering](#ai-assisted-development-workflow--context-engineering)
- [References & Authoritative Standards](#references--authoritative-standards)
- [License](#license)

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **ML & Analytics** | Python `>=3.12`, `scikit-learn` (`Pipeline`, `StandardScaler`, `RidgeCV`, `RandomForestRegressor`), `pandas`, `numpy`, `matplotlib`, `joblib`, Jupyter |
| **Model & Agent APIs** | `FastAPI`, `Uvicorn`, `Pydantic`, `Strands Agents SDK` (`strands-agents[gemini]`), `google-genai` (Vertex AI Gemini) |
| **Frontend UI** | `Streamlit`, `GCP Secret Manager`, timing-safe `hmac.compare_digest` authentication |
| **Cloud & MLOps (GCP)** | `Cloud Run Services` (scale-to-zero), `Cloud Run Jobs` (batch CT), `Cloud Storage` (immutable versioned artifact store + atomic pointer), `IAM` / Google `OIDC` service-to-service auth |
| **Packaging & Containers** | `uv` (`pyproject.toml`, `uv.lock`), Docker (`python:3.12-slim`) |

---

## Problem Statement & ML Framing

### Business Objective
A Medicare community outreach team has operational capacity to run preventive-care campaigns in approximately **3 counties per year** across a 58-county state. Older adults (`65+`) in some communities avoid routine checkups due to shared community stigma, allowing treatable conditions—diabetes, hypertension, and pneumonia—to escalate into **preventable hospitalizations**.

Following Google's [Introduction to ML Problem Framing](https://developers.google.com/machine-learning/problem-framing/framing) and [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml), the project explicitly separates the real-world intervention outcome from the supervised learning objective:

| Framing Dimension | Specification |
| :--- | :--- |
| **Ideal Outcome (Business Impact)** | Achieve a `≥10%` relative Year-1 lift in routine wellness checkups (`wellness_visit`) in campaign counties compared to equally high-need matched comparison counties (`#4–#6`), reducing long-term preventable hospitalizations per `1,000` enrollees. |
| **Model's Goal (In-Scope ML Task)** | **Supervised Regression:** Predict each county's **next-year (`Year Y+1`) preventable hospital stays per `1,000` enrollees** (`target_stays_per_1000`) strictly from `Year Y` features so counties can be ranked for annual outreach allocation. |
| **Geographic Unit & Row Grain** | Raw data (`one row per person per year`) is aggregated to **`(county_id, year)`** (`58` counties, `2024` enrollees ranging from `78` to `10,800`). Finer `community_id` units (`250` communities, as small as `6` enrollees) suffer severe small-area rate instability during training and are reserved for post-hoc **MAUP** sensitivity auditing. |
| **Temporal Leakage Controls** | Sorted by `["county_id", "year"]` with grouped `shift(-1)` to prevent cross-entity contamination; strict chronological `8 / 2 / 1` split (`train`: `2014–2021`, `val`: `2022–2023`, `test`: `2024`); `StandardScaler` fit on training rows only and bundled with the estimator inside a single `sklearn.pipeline.Pipeline`. |
| **Explicit Untested Assumption** | Outreach assumes informational campaigns can shift shared community stigma around seeing a doctor. This causal hypothesis cannot be validated from observational or synthetic utilization records alone. |

---

## System Architecture & Security

The project bridges interactive ML experimentation (`main.ipynb`, MLOps Level 0) into a decoupled, four-workload serverless architecture implementing **MLOps Level 1 (Continuous Training)** on Google Cloud Platform:

![Cloud Network & Application Topology](cloud_network_topology.png)

### Workload Breakdown

| Tier | Workload | Source | Access & Identity | Key Responsibilities |
| :--- | :--- | :--- | :--- | :--- |
| **1. Presentation Tier** | Cloud Run Service (`outreach-ui`) | [`src/workspace/ui/app.py`](src/workspace/ui/app.py) | Public HTTPS + Secret Manager Login Gate (`--session-affinity`) | Interactive Streamlit chat interface, live sidebar model-version badge, timing-safe credential verification (`hmac.compare_digest`), OIDC calls to `outreach-agent`. |
| **2. Agent Tier** | Cloud Run Service (`outreach-agent`) | [`src/workspace/agent/agent.py`](src/workspace/agent/agent.py)<br>[`src/workspace/agent/server.py`](src/workspace/agent/server.py) | Private IAM-only (`--no-allow-unauthenticated`, `403` to public) | FastAPI wrapper around `Strands Agents SDK` (`GeminiModel` on Vertex AI, `thinking_level="HIGH"`). Executes 4 deterministic `@tool` functions against `outreach-model`; stateless `POST /chat` forwarding enables horizontal scaling. |
| **3. Inference Tier** | Cloud Run Service (`outreach-model`) | [`model/server.py`](model/server.py) | Private IAM-only (`--no-allow-unauthenticated`, `403` to public) | FastAPI inference service serving serialized `Pipeline(StandardScaler + RidgeCV)` via `POST /predict`, `GET /health`, `GET /context`, `GET /comparison-2026`, `POST /reload`. Hot-reloads active model artifacts in `<2s` without container rebuilds. |
| **4. Continual Training** | Cloud Run Job (`outreach-retrain-job`) | [`src/workspace/training/pipeline.py`](src/workspace/training/pipeline.py) | Internal on-demand / scheduled execution only | Serverless batch job supporting `--mode=bootstrap`, `--mode=retrain`, and `--mode=reset`. Evaluates incoming `2026` outcomes, retrains `RidgeCV`, publishes immutable versioned artifacts, and atomically updates `models/active_version.json`. |
| **5. Artifact Registry** | Cloud Storage Bucket (or local dir) | `models/` & `data/` layout | Private bucket (least-privilege `objectViewer` / `objectAdmin`) | Stores raw CSV inputs, immutable version snapshots (`models/v1_2014_2024/`, `models/v2_2014_2025/`), `models/comparison_2026.json`, and the atomic pointer `models/active_version.json`. |

### Key Engineering Trade-Offs

1. **Zero-Trust Defense-in-Depth Without Static API Keys:** Only `outreach-ui` accepts public traffic. Downstream services (`outreach-agent` and `outreach-model`) enforce `--no-allow-unauthenticated` at Google's Front End (`403 Forbidden` to unauthenticated callers) and verify short-lived Google-signed **OIDC ID tokens** (`google.oauth2.id_token.fetch_id_token`) scoped to each service audience, backed by per-workload least-privilege service accounts.
2. **Cloud Run + GCS Hot-Reload vs. Vertex AI Prebuilt Prediction Container:**
   - *Dependency Parity:* The model pipeline is serialized with Python `>=3.12`, `scikit-learn>=1.9.1`, and `numpy>=2.5.5` ([`pyproject.toml`](pyproject.toml)), avoiding version mismatch with older prebuilt containers.
   - *Scale-to-Zero Cost & Vertex Portability:* Cloud Run scales to zero (`min-instances=0`, `$0` idle compute) while `model/server.py` honors `AIP_HTTP_PORT`, `AIP_HEALTH_ROUTE`, and `AIP_PREDICT_ROUTE` so the exact same container remains compatible with Vertex AI Custom Containers if dedicated always-on hardware is ever required.
3. **Immutable Artifacts + Atomic Version Pointer:** Separating model artifacts from Docker images allows `outreach-retrain-job` to publish new versions (`v2_2014_2025`) and flip `models/active_version.json` with zero downtime (`MODEL_REFRESH_TTL_SECONDS=1.5`, thread-safe lock) and instant rollback to immutable `v1_2014_2024`.
4. **Grounded Tool Calling Over Unconstrained LLM Reasoning:** All quantitative scores, rankings, and counterfactual deltas come strictly from the validated `scikit-learn` pipeline via deterministic `@tool` calls; Vertex AI Gemini synthesizes rankings, statewide benchmarks, and methodological caveats in plain English.

---

## ML Methodology, Benchmarks & Evaluation

### Dataset Summary

| Dataset | Granularity | Size | Purpose |
| :--- | :--- | :--- | :--- |
| [`data/outreach_person_year.csv`](data/outreach_person_year.csv) ([dictionary](data/outreach_person_year_dictionary.json)) | Person-year (`2014–2025`, enrollees aged `65–111`) | `720,878` rows, `15` cols (`89,675` people, `58` counties, `250` communities) | Aggregated to `696` county-years: `638` labeled modeling rows (`2014–2024`) + `58` unlabeled `2025` inference rows (predicting `2026`). |
| [`data/outreach_2026_person_year.csv`](data/outreach_2026_person_year.csv) ([dictionary](data/outreach_2026_person_year_dictionary.json)) | Person-year (`2026`, deterministic `seed=2027` via [`generate_2026_data.py`](src/workspace/training/generate_2026_data.py)) | `59,916` rows, `15` cols | Simulates Year-1 post-campaign actuals (`2026`) for out-of-time evaluation, unlocks `58` newly labeled `2025` training rows (`638 → 696`), and provides `2026` features to predict `2027`. |

### Feature Set (`11` Standardized Predictors)
All models consume `11` leak-free `Year Y` county-level features (holding identifiers `county_id`, `year`, and denominator `enrollees` out of `X` to prevent ID memorization, spurious linear time extrapolation, and population-scale confounding):
- **Demographics & Mortality:** `female_share`, `mean_age`, `died_this_year`
- **Routine Care & Recorded Chronic Conditions:** `wellness_visit`, `diabetes_on_record`, `hypertension_on_record`
- **Utilization & Autoregressive Lag-1 Rates (per 1,000 enrollees):** `office_visits_per_1000`, `urgentcare_visits_per_1000`, `er_visits_per_1000`, `preventable_stays_per_1000`, `other_stays_per_1000`

### Metric Design
- **Optimizing Metric — `MAE` (`mean_absolute_error`):** Linear error weighting in directly interpretable units (`stays per 1,000 enrollees`), preventing noisy small-population counties (e.g., `C03` with `78` enrollees, where one admission shifts the rate by `~12.8/1,000`) from hijacking model selection.
- **Diagnostic Metric — `RMSE` (`root_mean_squared_error`):** Quadratic penalty monitored alongside `MAE` to surface severe outlier misses.
- **Satisficing / Decision Check — Top-3 Prioritization Utility:** Evaluates whether the top-3 predicted counties represent genuinely high-need populations relative to the statewide average, matching operational capacity (`~3` counties/year).

### Validation Scoreboard (`2014–2021` Train, `2022–2023` Validation)

| Candidate Model | Key Configuration | Train MAE | Val MAE *(Optimizing)* | Val RMSE *(Diagnostic)* | `2022` Top-3 Overlap | `2023` Top-3 Overlap |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Ridge Regression (L2)`** *(Champion)* | `RidgeCV(alphas=[0.1, 1, 10, 50, 100])`, chosen `alpha=100.0` | `6.4810` | **`7.1150`** | `9.3251` | `0/3` | `1/3` |
| `Linear Regression (OLS)` | `fit_intercept=True` | `6.3993` | `7.1414` | `9.2268` | `0/3` | `1/3` |
| `Random Forest Regressor` | `200` trees, `max_depth=4`, `min_samples_leaf=5` | `5.6095` | `7.5631` | `9.7485` | `0/3` | `1/3` |
| `Dummy Mean` *(Zero-ML Baseline)* | `DummyRegressor(strategy="mean")` | `7.5380` | `7.5645` | `9.6488` | `N/A` | `N/A` |
| `Persistence` *(Zero-ML Baseline)* | Naive lag-1 (`ŷ_{Y+1} = y_Y`) | `9.2426` | `8.5267` | `11.9773` | `0/3` | `1/3` |

**Key Modeling Takeaways:**
- **Why `Persistence` underperformed even `Dummy Mean`:** Projecting one-year small-county spikes directly into the next year amplifies **regression to the mean** (`Val RMSE = 11.98`).
- **Why `RidgeCV` outperformed both `OLS` and `RandomForest`:** On a `464`-row noisy panel with largely additive/monotonic relationships, shallow trees overfit idiosyncratic county fluctuations (`Train MAE = 5.61` vs. `Val MAE = 7.56`), whereas `L2` regularization shrinks correlated utilization predictors (`er_visits_per_1000`, `office_visits_per_1000`, `preventable_stays_per_1000`) to improve out-of-sample generalization.
- **Interpretability & Domain Signal:** In standardized linear weights, `wellness_visit` (`-4.10`) is more than `2×` stronger than any other predictor, followed by `er_visits_per_1000` (`+1.76`) as a high-volume leading indicator of acute near-misses. Recorded chronic diagnoses (`diabetes_on_record`: `+0.68`, `hypertension_on_record`: `+0.40`) exhibit dampened weights due to **ascertainment bias** (undiagnosed disease in care-avoidant communities).

### Blind `2024` Holdout Test Performance (Predicting `2025` Outcomes)
Evaluated once on the untouched `2024` test split (`58` counties) before refitting on all `638` labeled rows (`2014–2024`):
- **Generalization:** `Test MAE = 7.0082` (`~7.01`), `Test RMSE = 9.2088` (`~9.21`) — consistent with `2022–2023` validation (`7.1150`).
- **Decision Utility:** Exact Top-3 overlap was `1/3` (`C21` at `54.42` stays/1,000), and all three predicted Top-3 counties (`C58`: `35.77`, `C08`: `39.69`, `C21`: `54.42`) exceeded the `2025` statewide mean (`30.96`), averaging **`43.30` actual preventable stays per 1,000 enrollees** (`+40%` above average county need).

---

## Continual Training Lifecycle (MLOps Level 1)

When new annual outcomes arrive (`data/outreach_2026_person_year.csv`), `src/workspace/training/pipeline.py` transitions the system cleanly from `v1_2014_2024` to `v2_2014_2025` without data leakage or service downtime:

| Lifecycle Stage | Model Version | Training Window | Inference Input → Target | Top-3 Priority Cohort | Matched Comparison (`#4–#6`) | Out-of-Time Evaluation Highlights |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (`--mode=bootstrap`)** | `v1_2014_2024` *(Immutable)* | `2014–2024` (`638` rows) | `2025` profiles → **`2026`** | `#1 C17` (`40.38`)<br>`#2 C21` (`40.37`)<br>`#3 C08` (`38.05`) | `#4 C15` (`37.34`)<br>`#5 C51` (`36.90`)<br>`#6 C58` (`36.78`) | Evaluated vs. `2026` synthetic actuals: **`MAE = 6.69`**, **`RMSE = 8.77`**; Top-3 campaign counties averaged **`47.54`** actual stays/1,000 vs. `30.87` statewide mean (`#4`, `#10`, `#5` of `58`) and achieved a **`+15.31%` relative checkup lift** (`71.85%` vs. `62.32%`, surpassing the `≥10%` Year-1 goal). |
| **Continual Retrain (`--mode=retrain`)** | `v2_2014_2025` | `2014–2025` (`696` rows, adding newly labeled `2025` rows) | `2026` profiles → **`2027`** | `#1 C15` (`36.37`)<br>`#2 C58` (`35.42`)<br>`#3 C37` (`35.33`) | Dynamically ranked `#4–#6` | Because `C17`, `C21`, and `C08` improved routine checkup rates in `2026`, `v2_2014_2025` automatically rotates `2027` outreach priority to remaining high-need counties (promoting two former matched comparison areas, `C15` and `C58`). |
| **Rollback (`--mode=reset`)** | `v1_2014_2024` | Restores immutable snapshot | `2025` profiles → **`2026`** | `#1 C17`, `#2 C21`, `#3 C08` | `#4 C15`, `#5 C51`, `#6 C58` | Removes `v2_2014_2025` artifacts and atomically repoints `models/active_version.json` to `v1_2014_2024`; `outreach-model` hot-reloads within `<2s`. |

---

## Grounded AI Agent Capabilities

The Strands SDK agent ([`src/workspace/agent/agent.py`](src/workspace/agent/agent.py)) integrates Vertex AI Gemini (`GEMINI_MODEL_ID`, default `gemini-4-hydrogen`, `GEMINI_THINKING_LEVEL=HIGH`) with four deterministic Python `@tool` functions backed by `outreach-model`:

| Agent Tool | Backing Model Endpoint | Purpose |
| :--- | :--- | :--- |
| `get_active_model_status` | `GET /health` | Reports live model version, training window, row count, and target prediction year. |
| `predict_county_outreach_need` | `GET /context` + `POST /predict` | Scores all `58` counties (or a requested subset), returns ranked Top-3 Campaign + `#4–#6` Matched Comparison roles alongside statewide averages, and guards against year mismatches (prompting retraining if `2027` is requested while `v1` is active). |
| `compare_2026_predictions_vs_actuals` | `GET /comparison-2026` | Summarizes `2026` statewide `MAE`/`RMSE`, actual Top-3 small-county spike dynamics (`C01`, `C42`, `C18`), and Year-1 routine care checkup lift vs. the `≥10%` objective. |
| `predict_custom_what_if` | `GET /context` + `POST /predict` | Executes counterfactual what-if simulations by applying feature overrides to any baseline county (or scoring a full 11-feature custom profile) and reporting exact delta stays per `1,000`. |

**Example Queries Supported in the Streamlit UI:**
- *"What are the Top 3 priority counties for 2026, and how do they compare to the statewide average?"*
- *"Compare our 2026 predictions against the actual 2026 outcomes and explain whether the Year-1 checkup lift goal was met."*
- *"What happens to County C17's predicted preventable stays if its wellness visit share increases to 0.75?"*
- *"After retraining to `v2_2014_2025`, which counties should receive the 2027 outreach campaign?"*

---

## Responsible AI, Limitations & Caveats

Aligned with [Model Cards for Model Reporting (Mitchell et al., 2019)](https://arxiv.org/abs/1810.03993):

- **Subgroup & Care-Access Equity Audit (`2022–2024` out-of-sample):** Evaluating mean signed error (`Actual - Predicted`) across demographic and access slices showed no systematic under-prediction for older counties (`≥ median age`: `-0.53`), younger counties (`-3.57`), higher/lower female-share counties (`-2.17` / `-1.93`), or care-avoidant counties (`<25th percentile` wellness visits: `-3.28`, predicting `35.35` vs. `32.07` actual).
- **MAUP (`community_id`) Sensitivity Audit (`2025`, `≥100` enrollees):** County-level averaging masks localized pockets of severe need. Community-level spot checks flagged neighborhoods running `+27` to `+34` stays/1,000 above their parent county averages—including `C55-01` (`84.75` vs. `51.02`), `C51-02` (`77.67` vs. `46.14`, `24%` checkup share), `C21-03` (`85.94`), `C49-01` (`70.80` inside `6,050`-enrollee `C49`), and `C27-01` (`68.70`). Any real-world deployment should pair county-level modeling with neighborhood-level field review.
- **Small-Population Variance:** Because rates normalize by enrollee count, small counties (e.g., `C03` at `78` enrollees, `C01` at `193` enrollees) experience high Poisson-like rate volatility year-to-year, explaining why exact Top-3 cutoff overlap can be low (`0/3` or `1/3`) even when predicted Top-3 cohorts consistently capture populations `+40%` to `+54%` above statewide need.
- **Ascertainment Bias:** `diabetes_on_record` and `hypertension_on_record` measure *documented* diagnoses, which undercount true disease prevalence wherever enrollees avoid doctors.
- **Out-of-Scope Uses:** Not intended for individual clinical risk scoring, medical diagnosis, or real-world Medicare resource allocation without real validated claims data, IRB/privacy governance, and causal experimental evaluation.

---

## Repository Structure

```text
.
├── main.ipynb                                  # End-to-end Phases 1–2 notebook (EDA, splits, benchmarks, equity, MAUP, model export)
├── cloud_network_topology.png                  # GCP serverless & zero-trust OIDC architecture diagram
├── GEMINI.md                                   # Context-engineering ruleset (Mentor Mode guardrails, stage gates & citations)
├── LICENSE                                     # MIT License
├── pyproject.toml                              # Root Python >=3.12 project & dependency specification (uv)
├── uv.lock                                     # Deterministic lockfile
├── data/
│   ├── outreach_person_year.csv                # Synthetic baseline dataset (2014–2025, 720,878 rows)
│   ├── outreach_person_year_dictionary.json    # Schema, designed patterns, definitions & caveats
│   ├── outreach_2026_person_year.csv           # Synthetic 2026 continual-training dataset (59,916 rows, seed=2027)
│   └── outreach_2026_person_year_dictionary.json
├── model/
│   ├── outreach_model.joblib                   # Serialized Pipeline(StandardScaler + RidgeCV) baseline artifact
│   ├── model_metadata.json                     # Version metrics, feature schema & explicit assumption
│   ├── server.py                               # FastAPI inference API with GCS/local hot-reloading & Vertex AIP_* support
│   ├── requirements.txt
│   └── Dockerfile
├── src/workspace/
│   ├── agent/
│   │   ├── agent.py                            # Strands SDK Gemini agent + 4 grounded @tool functions + OIDC client
│   │   ├── server.py                           # Stateless FastAPI /chat & /health service
│   │   ├── county_profiles_2025.json           # Local-static fallback county feature profiles
│   │   ├── requirements.txt
│   │   └── Dockerfile
│   ├── ui/
│   │   ├── app.py                              # Streamlit chat UI, Secret Manager login gate, live model badge
│   │   ├── requirements.txt
│   │   └── Dockerfile
│   └── training/
│       ├── pipeline.py                         # Continual training & rollback pipeline (--mode=bootstrap|retrain|reset)
│       ├── generate_2026_data.py               # Deterministic 2026 synthetic data generator (seed=2027)
│       ├── requirements.txt
│       └── Dockerfile
├── scripts/
│   └── generate_topology.py                    # Reproducible Matplotlib generator for cloud_network_topology.png
├── phase_1b_study_guide.md                     # Technical notes: problem framing, MAUP, leakage & metric selection
├── phase_2_study_guide.md                      # Technical notes: preprocessing, regularization, evaluation & equity audit
└── deployment_study_guide.md                   # Technical notes: Cloud Run, OIDC zero-trust, Secret Manager & MLOps CT
```

---

## Getting Started (Local & Cloud Run)

### Prerequisites
- **Python `>=3.12`** and [`uv`](https://docs.astral.sh/uv/) for local reproduction.
- **Google Cloud CLI (`gcloud`)** and a GCP project with **Vertex AI**, **Cloud Run**, **Cloud Storage**, and **Secret Manager** APIs enabled for live Gemini agent inference and cloud deployment.

### 1. Local Installation & ML Notebook
```bash
git clone https://github.com/alxmel/gemini_google_cloud_showcase.git
cd gemini_google_cloud_showcase
uv sync

# Explore data prep, benchmarks, fairness audit, and MAUP sensitivity analysis
uv run jupyter notebook main.ipynb
```

### 2. Run the Continual Training Pipeline & Microservices Locally
`ArtifactStore` in [`src/workspace/training/pipeline.py`](src/workspace/training/pipeline.py) supports local filesystem registries (`--local-dir`), allowing full end-to-end testing of hot-reloading without a GCS bucket:

```bash
# Bootstrap local versioned registry (writes models/v1_2014_2024/, comparison_2026.json, active_version.json)
uv run python src/workspace/training/pipeline.py --mode=bootstrap --local-dir=.

# Terminal 1 — Start Custom Model Inference API (hot-reloads from local models/)
MODEL_REGISTRY_DIR=. uv run uvicorn server:app --app-dir model --host 127.0.0.1 --port 8081

# Terminal 2 — Start Grounded Strands Gemini Agent API (requires Vertex AI ADC: `gcloud auth application-default login`)
GOOGLE_CLOUD_PROJECT=<YOUR_PROJECT_ID> \
GOOGLE_CLOUD_LOCATION=global \
GEMINI_MODEL_ID=gemini-4-hydrogen \
MODEL_SERVICE_URL=http://127.0.0.1:8081 \
uv run uvicorn server:app --app-dir src/workspace/agent --host 127.0.0.1 --port 8082

# Terminal 3 — Start Streamlit Frontend (env vars bypass Secret Manager for local dev)
APP_USERNAME=demo APP_PASSWORD=demo \
AGENT_SERVICE_URL=http://127.0.0.1:8082 \
uv run streamlit run src/workspace/ui/app.py
```

Trigger continual retraining (`v1_2014_2024 → v2_2014_2025`) or instant rollback locally while `outreach-model` is running:
```bash
# Retrain on 2014–2025 (+2026 actuals) -> model server hot-reloads v2_2014_2025 within ~1.5s
uv run python src/workspace/training/pipeline.py --mode=retrain --local-dir=.

# Instant rollback to immutable baseline v1_2014_2024
uv run python src/workspace/training/pipeline.py --mode=reset --local-dir=.
```

### 3. Reproducible Serverless Deployment on Google Cloud Run
Set your project parameters, provision least-privilege service accounts (`outreach-model-sa`, `outreach-agent-sa`, `outreach-ui-sa`, `outreach-retrain-sa`), upload `data/*.csv` to your private GCS bucket, and create Secret Manager entries (`streamlit-auth-username`, `streamlit-auth-password`), then deploy all four workloads from source:

```bash
export PROJECT_ID="<YOUR_PROJECT_ID>"
export REGION="us-central1"
export BUCKET_NAME="<YOUR_MLOPS_BUCKET>"

# 1. Deploy Private Custom Model Service (GCS hot-reload)
gcloud run deploy outreach-model \
  --source=model \
  --region="$REGION" \
  --project="$PROJECT_ID" \
  --service-account="outreach-model-sa@${PROJECT_ID}.iam.gserviceaccount.com" \
  --no-allow-unauthenticated \
  --set-env-vars="GOOGLE_CLOUD_PROJECT=${PROJECT_ID},MODEL_REGISTRY_BUCKET=${BUCKET_NAME}"

export MODEL_SERVICE_URL="$(gcloud run services describe outreach-model --region="$REGION" --project="$PROJECT_ID" --format='value(status.url)')"

# 2. Deploy Private Strands + Vertex AI Gemini Agent Service
gcloud run deploy outreach-agent \
  --source=src/workspace/agent \
  --region="$REGION" \
  --project="$PROJECT_ID" \
  --service-account="outreach-agent-sa@${PROJECT_ID}.iam.gserviceaccount.com" \
  --no-allow-unauthenticated \
  --memory=1Gi --timeout=180 \
  --set-env-vars="GOOGLE_CLOUD_PROJECT=${PROJECT_ID},GOOGLE_CLOUD_LOCATION=global,GEMINI_MODEL_ID=gemini-4-hydrogen,GEMINI_THINKING_LEVEL=HIGH,MODEL_SERVICE_URL=${MODEL_SERVICE_URL}"

export AGENT_SERVICE_URL="$(gcloud run services describe outreach-agent --region="$REGION" --project="$PROJECT_ID" --format='value(status.url)')"

# 3. Deploy Public Streamlit Frontend (Secret Manager login gate + session affinity)
gcloud run deploy outreach-ui \
  --source=src/workspace/ui \
  --region="$REGION" \
  --project="$PROJECT_ID" \
  --service-account="outreach-ui-sa@${PROJECT_ID}.iam.gserviceaccount.com" \
  --no-invoker-iam-check \
  --session-affinity \
  --set-env-vars="GOOGLE_CLOUD_PROJECT=${PROJECT_ID},AGENT_SERVICE_URL=${AGENT_SERVICE_URL}" \
  --set-secrets="APP_USERNAME=streamlit-auth-username:latest,APP_PASSWORD=streamlit-auth-password:latest"

# 4. Deploy & Execute Continual Training Batch Job (bootstrap -> retrain -> reset)
gcloud run jobs deploy outreach-retrain-job \
  --source=src/workspace/training \
  --region="$REGION" \
  --project="$PROJECT_ID" \
  --service-account="outreach-retrain-sa@${PROJECT_ID}.iam.gserviceaccount.com" \
  --memory=1Gi --cpu=1 --max-retries=1 --task-timeout=300s \
  --set-env-vars="GOOGLE_CLOUD_PROJECT=${PROJECT_ID},MODEL_REGISTRY_BUCKET=${BUCKET_NAME}"

gcloud run jobs execute outreach-retrain-job --args="--mode=bootstrap" --region="$REGION" --project="$PROJECT_ID" --wait
gcloud run jobs execute outreach-retrain-job --args="--mode=retrain"   --region="$REGION" --project="$PROJECT_ID" --wait
gcloud run jobs execute outreach-retrain-job --args="--mode=reset"     --region="$REGION" --project="$PROJECT_ID" --wait
```

---

## AI-Assisted Development Workflow & Context Engineering

Separate from the deployed Vertex AI Gemini runtime agent (`outreach-agent`), Gemini was not used solely as an autonomous coding assistant during development—I engineered custom persistent instructions in [`GEMINI.md`](GEMINI.md) (loaded as context on every prompt) to operate in a structured **Mentor Mode** throughout ML problem framing, data preparation, modeling, and evaluation, before pairing under explicit direction on cloud deployment and tooling.

Key context-engineering guardrails defined in [`GEMINI.md`](GEMINI.md):
- **No Autonomous Edits or Execution:** Disabled unprompted code edits and command execution so core ML analysis, feature engineering, and evaluation decisions remained human-authored and verified.
- **Socratic Review & Stage Gates:** Enforced written rationale artifacts (geographic-unit justification, Supervised Regression framing, metric roles) and understanding checks before advancing across lifecycle phases.
- **Mandatory Documentation Grounding:** Required confidence levels and official documentation citations (Google ML guides, `scikit-learn` docs, GCP architecture references) for every technical claim.

### Companion Study Guides & Engineering Decision Notes
To capture conceptual trade-offs and the *"why"* behind key modeling and architectural decisions from each session, three deep-dive reference guides were produced alongside the code:
- [`phase_1b_study_guide.md`](phase_1b_study_guide.md) — Geographic unit justification, Supervised Regression framing, temporal leakage rules, ascertainment bias, and metric design.
- [`phase_2_study_guide.md`](phase_2_study_guide.md) — Data aggregation, chronological splitting, `StandardScaler` + `RidgeCV` regularization, benchmark comparisons, equity auditing, and MAUP sensitivity analysis.
- [`deployment_study_guide.md`](deployment_study_guide.md) — Serverless architecture decisions, Cloud Run Services vs. Jobs, OIDC service-to-service authentication, Secret Manager integration, and MLOps Level 1 Continuous Training.

---

## References & Authoritative Standards
- **GitHub Docs — About READMEs:** https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes
- **Model Cards for Model Reporting (Mitchell et al., ACM FAT\* 2019):** https://arxiv.org/abs/1810.03993
- **Google — Introduction to ML Problem Framing:** https://developers.google.com/machine-learning/problem-framing/framing
- **Google — Rules of Machine Learning (Martin Zinkevich):** https://developers.google.com/machine-learning/guides/rules-of-ml
- **Google Cloud Architecture Center — MLOps Continuous Delivery & Automation Pipelines:** https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning
- **The Twelve-Factor App (Stateless Processes & Environment Config):** https://12factor.net/
- **scikit-learn Documentation — Pipelines, `RidgeCV`, Regression Metrics & Model Persistence:** https://scikit-learn.org/stable/model_persistence.html & https://scikit-learn.org/stable/common_pitfalls.html#data-leakage
- **Google Cloud Run — Python Services, Jobs, OIDC Service-to-Service Auth & Secret Manager:** https://cloud.google.com/run/docs/authenticating/service-to-service & https://cloud.google.com/run/docs/create-jobs & https://cloud.google.com/run/docs/configuring/services/secrets
- **Vertex AI — Custom Containers & Function Calling:** https://cloud.google.com/vertex-ai/docs/predictions/custom-container-requirements & https://cloud.google.com/vertex-ai/generative-ai/docs/multimodal/function-calling
- **Google GenAI Python SDK (`google-genai`):** https://googleapis.github.io/python-genai/
- **Strands Agents SDK (`GeminiModel` & `@tool`):** https://strandsagents.com/latest/documentation/docs/user-guide/concepts/model-providers/gemini/
- **Streamlit Chat Elements (`st.chat_message`):** https://docs.streamlit.io/develop/api-reference/chat/st.chat_message

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
