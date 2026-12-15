# Phases 3 & 4 Complete Reference & Study Guide: Serverless Deployment, Security & Continual Model Training (MLOps)

**Created:** 2026-12-07 | **GCP Project:** `<project_name>` (`<region>`)  
**Purpose:** End-to-end architectural reference and interview study guide covering **Phases 3 & 4** of Google's *Managing ML Projects* framework—**Custom Model Serving**, **Vertex AI Gemini 4 `Hydrogen` Agent Integration**, **Public Streamlit UI + Secret Manager Security**, and **Continual Model Training (CT) with Instant Rollback/Reset** on Google Cloud Platform.

---

## Part 1: End-to-End Deployed Architecture Overview

In Phases 1–2 (`main.ipynb`), our work lived at **Google MLOps Level 0** (interactive notebook experimentation producing a static `model/outreach_model.joblib` file). To turn that artifact into a live, secure, continually trainable system following **KISS** (*Keep It Simple, Stupid*) and **DRY** (*Don't Repeat Yourself*), we deployed four decoupled serverless workloads in `<project_name>`:

![Cloud Network & Application Topology](cloud_network_topology.png)

```text
[ Public Internet User ]
          │  HTTPS + WebSocket (Protected by Secret Manager Login Gate)
          ▼
┌──────────────────────────────────────────────────────────┐
│ 1. outreach-ui (Cloud Run Service — Public)              │
│    • Streamlit Frontend (avatar)                         │
│    • Reads credentials from GCP Secret Manager           │
│    • Identity: outreach-ui-sa (Least-Privilege)          │
└───────────────────────────┬──────────────────────────────┘
                            │  Private HTTPS + Google OIDC ID Token
                            ▼
┌──────────────────────────────────────────────────────────┐
│ 2. outreach-agent (Cloud Run Service — Private IAM)      │
│    • Strands SDK Agent + Vertex AI Gemini 4 Hydrogen     │
│    • Tools: status, 2026/2027 ranking, 2026 eval, what-if│
│    • Identity: outreach-agent-sa (roles/aiplatform.user) │
└───────────────────────────┬──────────────────────────────┘
                            │  Private HTTPS + Google OIDC ID Token
                            ▼
┌──────────────────────────────────────────────────────────┐
│ 3. outreach-model (Cloud Run Service — Private IAM)      │
│    • FastAPI + scikit-learn Pipeline (Scaler + RidgeCV)  │
│    • Hot-reloads active model version from GCS (< 2s)    │
│    • Identity: outreach-model-sa (Read-Only GCS Models)  │
└───────────────────────────▲──────────────────────────────┘
                            │  Reads models/active_version.json
┌───────────────────────────┴──────────────────────────────┐
│ 4. gs://<bucket_name> (Cloud Storage)│
│    • data/: 2014-2025 CSV + new 2026 synthetic CSV       │
│    • models/v1_2014_2024/: Immutable baseline snapshot   │
│    • models/v2_2014_2025/: Continually retrained bundle  │
│    • models/active_version.json: Atomic version pointer  │
└───────────────────────────▲──────────────────────────────┘
                            │  Writes v2 & flips active_version.json
┌───────────────────────────┴──────────────────────────────┐
│ 5. outreach-retrain-job (Cloud Run Job — On-Demand Batch)│
│    • Runs src/workspace/training/pipeline.py             │
│    • --mode=retrain (2014-2025 -> Predicts 2027)         │
│    • --mode=reset   (Instant 3s rollback to v1 for demos)│
└──────────────────────────────────────────────────────────┘
```

| Component | GCP Service | Runtime Service Account | Exposure | Idle Cost |
| :--- | :--- | :--- | :--- | :---: |
| **Frontend UI** (`outreach-ui`) | Cloud Run Service | `outreach-ui-sa` | Public HTTPS + App Login | **\$0** (`min=0`) |
| **AI Agent** (`outreach-agent`) | Cloud Run Service | `outreach-agent-sa` | Private (`403` to public) | **\$0** (`min=0`) |
| **Custom Model** (`outreach-model`) | Cloud Run Service | `outreach-model-sa` | Private (`403` to public) | **\$0** (`min=0`) |
| **Retraining Pipeline** (`outreach-retrain-job`) | Cloud Run Job | `outreach-retrain-sa` | Internal Trigger Only | **\$0** (pay-per-run) |
| **Data & Model Store** (`<bucket>`) | Cloud Storage (GCS) | Accessed via IAM only | Private Bucket | Pennies/mo |

---

## Part 2: Component-by-Component Deep Dive (The *What* and the *Why*)

### 1. Custom ML Model Deployment (`outreach-model`)

* **What We Deployed:**
  * A containerized `python:3.12-slim` FastAPI microservice (`model/server.py`) serving our serialized `sklearn.pipeline.Pipeline` (`StandardScaler` + `RidgeCV`) behind `POST /predict`, `GET /health`, `GET /context`, and `GET /comparison-2026`.
  * Dynamically watches `gs://<bucket_name>/models/active_version.json` and hot-swaps model artifacts in memory whenever a new version is promoted.
* **Why We Built It This Way:**
  1. **Eliminating Training-Serving Skew (*Zinkevich Rule #29 & #32*):** Saving `StandardScaler` and `RidgeCV` inside one `Pipeline` guarantees that inference requests are standardized using the exact $\mu_{\text{train}}$ and $\sigma_{\text{train}}$ learned during training—never raw unscaled numbers and never re-fit test statistics.
  2. **Runtime & Dependency Parity:** Our model was trained on Python `>= 3.12` with `scikit-learn >= 1.9.1` and `numpy >= 2.5.5`. Vertex AI's latest prebuilt scikit-learn prediction container (`sklearn-cpu.1-6`) ships Python `3.10` and `scikit-learn 1.6.1`, which breaks `joblib` pickle deserialization unless you build a custom container anyway.
  3. **Serverless Cost Efficiency (KISS):** Vertex AI Online Prediction Endpoints provision dedicated VMs that **cannot scale to zero** (`min-replica-count >= 1`, costing ~\$70+/month even with zero traffic). Deploying our FastAPI container on **Cloud Run** gives `< 2` minute deployments, automatic scale-to-zero (`\$0` when idle), and—because `model/server.py` honors `AIP_HTTP_PORT`, `AIP_HEALTH_ROUTE`, and `AIP_PREDICT_ROUTE`—remains 100% compatible with Vertex AI Custom Containers if high-throughput dedicated hardware is ever needed later.
* **Further Reading & Citations:**
  * **Industry / Google ML Guidance:**
    * [Google Rules of Machine Learning — Rules #4, #29 & #32 (Training-Serving Skew)](https://developers.google.com/machine-learning/guides/rules-of-ml)
    * [scikit-learn: Model Persistence & Production Pitfalls](https://scikit-learn.org/stable/model_persistence.html)
  * **GCP Implementation:**
    * [Google Cloud Run: Deploying Python Services from Source](https://cloud.google.com/run/docs/quickstarts/build-and-deploy/deploy-python-service)
    * [Vertex AI: Prebuilt vs. Custom Prediction Container Requirements](https://cloud.google.com/vertex-ai/docs/predictions/custom-container-requirements)

---

### 2. Custom AI Agent Deployment (`outreach-agent` + Gemini 4 `Hydrogen`)

* **What We Deployed:**
  * Updated `src/workspace/agent/agent.py` from AWS `BedrockModel` to `strands.models.gemini.GeminiModel` (`strands-agents[gemini]`, powered by the official `google-genai` SDK) targeting **Vertex AI Gemini 4 `Hydrogen`** (`model_id="gemini-4-hydrogen"`, `vertexai=True`, `location="global"`, `thinking_config={"thinking_level": "HIGH"}`).
  * Equipped the agent with four deterministic `@tool` functions (`get_active_model_status`, `predict_county_outreach_need`, `compare_2026_predictions_vs_actuals`, and `predict_custom_what_if`) exposed over a private Cloud Run FastAPI service (`POST /chat`).
* **Why We Built It This Way:**
  1. **Grounded Tool Use Over LLM Guessing:** Large Language Models excel at reasoning, synthesis, and stakeholder explanation—not memorizing or calculating 11-feature Ridge Regression dot products. Forcing `gemini-4-hydrogen` to invoke `outreach-model` via `@tool` calls ensures every county score (`40.38`, `40.37`, `38.05`) comes strictly from our validated ML model while Gemini explains caveats (synthetic data, ascertainment bias, untested stigma assumption) in plain English.
  2. **Cloud Run vs. Vertex AI Agent Engine (KISS & DRY):** Vertex AI Agent Engine is a managed runtime optimized around Google's Agent Development Kit (ADK). Because our agent was already authored in the **Strands Agents SDK**, wrapping it in a lightweight FastAPI `/chat` endpoint on **Cloud Run** avoided rewriting the agent framework, reused the exact same Docker/Cloud Run pattern (**DRY**), and authenticated keylessly to Vertex AI via its attached service account (`outreach-agent-sa` with `roles/aiplatform.user`).
  3. **Stateless Conversation Forwarding:** Instead of pinning user memory inside one container's RAM (which breaks when Cloud Run scales horizontally or scales down to zero), `outreach-ui` passes `history` on each `/chat` call so any container instance can reconstruct the Strands `Agent(messages=...)` context statelessly.
* **Further Reading & Citations:**
  * **Industry / Google ML Guidance:**
    * [Google Cloud Architecture: Grounding GenAI & Function Calling Best Practices](https://cloud.google.com/vertex-ai/generative-ai/docs/multimodal/function-calling)
    * [The Twelve-Factor App — Factor VI: Execute the App as Stateless Processes](https://12factor.net/processes)
  * **GCP & SDK Implementation:**
    * [Google GenAI Python SDK (`google-genai`) & Thinking Config](https://googleapis.github.io/python-genai/)
    * [Vertex AI Agent Engine vs. Cloud Run Overview](https://cloud.google.com/vertex-ai/generative-ai/docs/agent-engine/overview)
    * [Strands Agents SDK: Google Gemini Model Provider](https://strandsagents.com/latest/documentation/docs/user-guide/concepts/model-providers/gemini/)

---

### 3. Public Streamlit Frontend & Authentication (`outreach-ui` + Secret Manager)

* **What We Deployed:**
  * Updated `src/workspace/ui/app.py` with the welcome/login banner (`avatar.jpeg`), assistant chat avatar (`avatar.jpeg`), a live sidebar **Active ML Model** version badge, a server-side login gate backed by **GCP Secret Manager** (`streamlit-auth-username` and `streamlit-auth-password`), and OIDC-authenticated calls to `outreach-agent`.
* **Why We Built It This Way:**
  1. **Defense-in-Depth (Zero-Trust Tiering):** Only `outreach-ui` is reachable from the public internet. Both `outreach-agent` and `outreach-model` are deployed with `--no-allow-unauthenticated`, meaning Google's Front End (GFE) rejects direct internet requests with `403 Forbidden` before a container even wakes up. Even if a bot scans the backend URLs, it cannot invoke Gemini or your model.
  2. **Secret Manager + `hmac.compare_digest` vs. Firebase Auth (KISS):** Setting up Firebase Authentication / Identity Platform requires configuring external identity providers, client-side Web API keys, and JWT refresh plumbing—unnecessary complexity for a single-gate PoC showcase. Mounting credentials from **GCP Secret Manager** via Cloud Run's `--set-secrets` keeps plaintext passwords 100% out of Git and Docker images, while Python's `hmac.compare_digest()` prevents timing side-channel attacks.
  3. **WebSocket Session Affinity:** Streamlit maintains live browser state over persistent WebSockets. Enabling `--session-affinity` and disabling conflicting proxy checks (`--server.enableCORS=false`, `--server.enableXsrfProtection=false`) prevents dropped connections behind Cloud Run's managed TLS load balancer.
* **Further Reading & Citations:**
  * **Industry / Security Best Practices:**
    * [OWASP Authentication Cheat Sheet & Timing-Safe Secret Comparison](https://cheatsheetseries.owasp.org/cheatsheets/Authentication_Cheat_Sheet.html)
    * [The Twelve-Factor App — Factor III: Store Config & Secrets in the Environment](https://12factor.net/config)
  * **GCP & Streamlit Implementation:**
    * [Cloud Run: Configuring Secret Manager Secrets](https://cloud.google.com/run/docs/configuring/services/secrets)
    * [Cloud Run: Authenticating Service-to-Service (OIDC ID Tokens)](https://cloud.google.com/run/docs/authenticating/service-to-service)
    * [Cloud Run: WebSockets & Session Affinity](https://cloud.google.com/run/docs/triggering/websockets)
    * [Streamlit Documentation: `st.chat_message` & Session State](https://docs.streamlit.io/develop/api-reference/chat/st.chat_message)

---

### 4. Continual Model Training & Demo Reset Pipeline (`outreach-retrain-job` + GCS)

* **What We Deployed:**
  * Generated `data/outreach_2026_person_year.csv` (`59,916` synthetic 2026 enrollee records preserving cohort aging, county quirks, ascertainment bias, and a `+15.31%` relative checkup lift in 2026 campaign counties `C17`, `C21`, `C08`).
  * Deployed `src/workspace/training/pipeline.py` as a serverless **Google Cloud Run Job** (`outreach-retrain-job`) backed by **Google Cloud Storage** (`gs://<bucket_name>/`).
* **Why We Built It This Way:**
  1. **Advancing from MLOps Level 0 to MLOps Level 1 (Continuous Training — CT):** In the real world, models decay as populations age, flu severity shifts, and interventions (like our 2026 outreach campaign in `C17`, `C21`, `C08`) change community checkup behavior (**data & concept drift**; *Zinkevich Rule #37*). Automating data aggregation, chronological holdout evaluation (`2025 -> 2026 MAE = 6.69`), full refitting (`696` county-years, `2014–2025`), and promotion ensures next year's (`2027`) outreach budget rotates to newly highest-need counties (`C15`, `C58`, `C37`—notably promoting two of 2026's matched comparison areas!).
  2. **Decoupling Artifacts from Containers (Zero-Downtime Promotion & Instant Rollback):** If model weights only lived inside `outreach-model`'s Docker image, every retrain would require a 2-minute Cloud Build image build and container rollout. Storing immutable versioned folders (`models/v1_2014_2024/` and `models/v2_2014_2025/`) in **Cloud Storage** with an atomic pointer (`models/active_version.json`) lets `outreach-model` hot-swap versions in `< 2` seconds—and lets you **reset after practice rehearsals back to `v1_2014_2024` in ~3 seconds** (`--mode=reset`) without ever touching `v1`'s immutable weights!
  3. **Cloud Run Jobs vs. Vertex AI Pipelines (KISS):** Vertex AI Pipelines (Kubeflow) excels at multi-hour, multi-step GPU DAGs, but incurs 5–10 minute pod spin-up overhead per run. For a single-container tabular scikit-learn retraining script that finishes in `< 8` seconds, **Cloud Run Jobs** is GCP's purpose-built serverless batch runner—scaling to `\$0` when not executing and triggerable via one CLI command, GCP Console button, or Cloud Scheduler cron trigger.
* **Further Reading & Citations:**
  * **Industry / Google ML Guidance:**
    * [Google Cloud Architecture Center: MLOps — Continuous Delivery and Automation Pipelines in Machine Learning (Level 0 vs. Level 1 CT)](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)
    * [Google ML Crash Course: Production ML Systems & Retraining Strategies](https://developers.google.com/machine-learning/crash-course/production-ml-systems)
  * **GCP Implementation:**
    * [Cloud Run Jobs: Creating & Executing Batch Jobs](https://cloud.google.com/run/docs/create-jobs)
    * [Google Cloud Storage: Object Versioning & Atomic Metadata](https://cloud.google.com/storage/docs/overview)

---

## Part 3: Plain-English Deep Dive on Production "Fuzzy Spots"

### Fuzzy Spot #1: Cloud Run **Service** vs. Cloud Run **Job**
Beginners on GCP often wonder why `outreach-model` is a **Cloud Run Service** while `outreach-retrain-job` is a **Cloud Run Job**, even though both run Python Docker containers!
* **Cloud Run Service = A Restaurant Waiter:** Starts up when an HTTP request arrives (`POST /predict` or `POST /chat`), must answer quickly before the HTTP timeout, and stays ready for concurrent web requests.
* **Cloud Run Job = A Night-Shift Baker:** Has **no web URL** and listens on **no HTTP port**. You trigger it (`gcloud run jobs execute`), it runs `python pipeline.py --mode=retrain` from top to bottom, saves the freshly baked model to Cloud Storage, and exits cleanly (`exit code 0`), billing \$0 the instant it finishes!

---

### Fuzzy Spot #2: How Adding `2026` Actuals Unlocked `58` New Training Rows (`638` $\rightarrow$ `696`) Without Leakage
Remember **Fuzzy Spot #1** in `phase_2_study_guide.md`: in `v1_2014_2024`, our `2025` county rows had `target_stays_per_1000 = NaN` because `2026` hadn't happened yet—so we could only train on `2014–2024` (`58 × 11 = 638` rows) and held `2025` aside for inference.

Watch what happens on **January 1, 2027**, once `data/outreach_2026_person_year.csv` arrives:

| County-Year Row | Status in Baseline `v1_2014_2024` | Status in Retrained `v2_2014_2025` |
| :--- | :--- | :--- |
| **`2014–2024`** (`638` rows) | **Training Set** (targets = `2015–2025` stays) | **Training Set** (targets = `2015–2025` stays) |
| **`2025`** (`58` rows) | **Unlabeled Inference Row** (`target = NaN` $\rightarrow$ predicts `2026`) | **Newly Labeled Training Row!** (`target` = actual `2026` stays $\rightarrow$ joins training set = **`696` rows**) |
| **`2026`** (`58` rows) | Did not exist yet | **New Unlabeled Inference Row** (`target = NaN` $\rightarrow$ predicts **`2027`**) |

Nothing leaks from the future because on January 1, `2027`, all of `2026` is in the rearview mirror!

---

### Fuzzy Spot #3: Why Immutable Snapshots + Atomic Pointers Solve Practice Rehearsals AND Production Rollbacks
In production ML, overwriting `outreach_model.joblib` in place is dangerous: if a newly trained model has a bug (or if you are rehearsing a live demo!), the old model is gone forever.

Instead, we use the **Immutable Artifact + Pointer Pattern**:
1. **`models/v1_2014_2024/`** is written once during bootstrap and **never modified**.
2. **`models/v2_2014_2025/`** is written into its own separate folder whenever `--mode=retrain` runs.
3. **`models/active_version.json`** is a 3-line JSON file (`{"active_version": "v1_2014_2024"}` or `"v2_2014_2025"`).
   * **Rehearsing before your talk?** Run `--mode=retrain` $\rightarrow$ test `2027` predictions $\rightarrow$ run `--mode=reset` $\rightarrow$ `active_version.json` points right back to `v1_2014_2024` in 3 seconds!
   * **Bad model in real industry production?** Point `active_version.json` back to `v1` for an instant 3-second production rollback!

---

### Fuzzy Spot #4: Two Different Locks on Two Different Doors (Secret Manager Login vs. Cloud Run OIDC IAM)
Our system uses **two** authentication mechanisms because there are **two** different types of callers:
1. **Human $\rightarrow$ `outreach-ui` (Application Login via Secret Manager):** Random humans on the internet don't have IAM Service Accounts in your GCP project. So Cloud Run lets HTTPS traffic reach Streamlit (`--no-invoker-iam-check`), and `require_login()` checks the human's username/password against **GCP Secret Manager**.
2. **`outreach-ui` $\rightarrow$ `outreach-agent` $\rightarrow$ `outreach-model` (Machine-to-Machine via Google OIDC):** Microservices *do* have GCP Service Accounts (`outreach-ui-sa` and `outreach-agent-sa`). Each caller asks Google's internal metadata server for a short-lived, cryptographically signed **OIDC ID Token** (`Authorization: Bearer <token>`) scoped to the downstream URL, and Google's Front End verifies `roles/run.invoker` automatically—zero static API keys to rotate or leak!
