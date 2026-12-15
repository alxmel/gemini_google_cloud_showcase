# Phase 1b Reference & Study Guide: Problem Framing Fuzzy Spots

**Created:** 2026-11-25 (End of Session 3)  
**Purpose:** Consolidated Phase 1b approved framing reference, plain-English explanations with worked examples for concepts that felt fuzzy, and official documentation links to review alongside Phase 2.

---

## Part 1: Approved Phase 1b Reference Artifact

### 1. Geographic Unit of Analysis Justification (Gate #1)
We select **`county_id`** (`58` counties; `2024` enrollees: `min = 78`, `median = 522`, `max = 10,800`) over **`community_id`** (`250` communities; `2024` enrollees: `min = 6`, `median = 140`, `max = 3,427`) as our primary unit of analysis because tiny communities like `C37-03` (`6` enrollees, where a single hospital stay spikes the rate by `~167 per 1,000`) suffer severe **small-area estimate instability**. Two spatial caveats still apply:
1. **MAUP (Aggregation Masking):** Grouping communities into large counties (`C50` has `10,800` enrollees) averages neighborhoods together and can hide high-need pockets inside an otherwise healthy county, so we will run a `community_id` sensitivity check in **Phase 2c**.
2. **Small-County Rate Noise:** Even at the county level, `C03` has only `78` enrollees (`~12.8 per 1,000` jump per stay), so we must watch small-county noise during evaluation.

### 2. Supervised Regression Framing (Gate #2A)
* **Ideal Outcome vs. Model's Goal:**
  * *Ideal Outcome (Real-World Impact):* Raise Year-1 routine care (`wellness_visit` share $\ge 10\%$ higher relative to equally high-need comparison areas) and reduce long-term preventable hospitalizations per 1,000 Medicare enrollees (65+) through community outreach. **Explicit Untested Assumption:** Outreach information can shift shared community stigma around seeing a doctor (assumed, not testable with our data).
  * *Model's Goal (ML Task):* Predict each county's next-year preventable hospitalization rate per 1,000 enrollees so the team can rank counties and choose the ~3 highest-need areas each year.
* **ML Problem Type & Row Grain:** **Supervised Regression**, because we learn from historical labeled examples to predict a continuous numerical rate. After aggregation, each modeling row represents **one county in one calendar year** `(county_id, year)`.
* **Target Variable ($y$) & Leakage Rule:** For county $c$ in Year $Y$, features ($X$) use **only data from Year $Y$ or earlier**, and the target $y$ is **next year's (`Year Y+1`) preventable hospital stay rate**:
  $$y_{c, Y} = 1{,}000 \times \frac{\sum \text{preventable\_stays}_{c, Y+1}}{\text{enrollees}_{c, Y+1}}$$
  Including any data from Year $Y+1$ in $X$ introduces **temporal data leakage**.
* **Data Caveats:**
  1. *Synthetic data:* Validates whether our ML workflow works, not facts about real California counties.
  2. *Ascertainment (recording) bias:* `diabetes_on_record` and `hypertension_on_record` reflect **recorded** diagnoses (which require a prior doctor visit), so they undercount true disease in high-stigma areas where enrollees avoid care.

### 3. Technical Success-Metrics Table (Gate #2B — Zinkevich Rule #2)

| Metric | Plain-English Meaning | Role | Why It Fits Our Problem |
| :--- | :--- | :--- | :--- |
| **`MAE`** (`mean_absolute_error`) | Average absolute gap $\|y - \hat{y}\|$ between actual and predicted stays per 1,000 enrollees. | **Optimizing** (Primary scoreboard) | Directly interpretable in `stays per 1,000` and weights all errors linearly, so random spikes in small counties (like `C03` with `78` enrollees) don't hijack model selection. |
| **`RMSE`** (`root_mean_squared_error`) | Squares errors before averaging, then takes $\sqrt{\cdot}$ to return to `stays per 1,000` units. | **Diagnostic** (Outlier check) | Punishes big misses heavily (`10² = 100`). Comparing `RMSE` against `MAE` tells us quickly whether a few counties have huge prediction errors. |
| **Top-3 Ranking Check** | How many of the model's top 3 predicted counties actually land among next year's highest-need counties (vs. a naive baseline). | **Satisficing / Decision Check** | Ties model output directly to the outreach team's real-world capacity of **~3 areas per year**. |

---

## Part 2: Plain-English Deep Dive on the Fuzzy Spots

### Fuzzy Spot #1: MAUP ("Gerrymandering" vs. Aggregation Masking) & Small-Area Noise
* **Why your "gerrymandering" instinct was half-right:** The **Modifiable Areal Unit Problem (MAUP)** has two classic mechanisms:
  1. **Zonal Effect (like gerrymandering):** Redrawing map borders while keeping the same number of areas changes statistics.
  2. **Scale / Aggregation Effect (our main issue here):** Combining small neighborhoods (`community_id`) into big counties (`county_id`) averages numbers together.
* **Concrete example of Aggregation Masking:** Suppose giant County `C50` (`10,800` enrollees) has four healthy communities with `10` stays per 1,000 (`9,800` people) and one struggling community with `90` stays per 1,000 (`1,000` people). Combined, County `C50` averages `~17.4` stays per 1,000—looking completely fine overall while hiding `1,000` seniors in crisis!
* **How our workflow handles both risks:**
  * **Phase 2a–2b:** Aggregate and train on **`county_id`** so tiny `6`-enrollee communities don't wreck our model with random noise.
  * **Phase 2c:** Run a sensitivity check on **`community_id`** (and inspect small counties like `C03` at `78` enrollees) so hidden pockets and noisy small denominators aren't overlooked.

---

### Fuzzy Spot #2: Ideal Outcome vs. Model's Goal
* **Why "sortable results" wasn't the Ideal Outcome:** A sortable list of predictions is a **software/model output**. Even a perfect spreadsheet doesn't keep a single senior out of the hospital by itself!
* **The Mental Shortcut:** Ask *"If machine learning disappeared tomorrow, what would the outreach team still want to achieve in the real world?"*
  * **Ideal Outcome (Business/Health Impact):** More seniors getting annual checkups (`>= 10%` relative lift in Year 1) and fewer preventable hospitalizations long term.
  * **Model's Goal (ML's Job):** Predict each county's next-year preventable stay rate per 1,000 enrollees accurately enough to pick the ~3 highest-need counties.
* **Why senior engineers separate them:** Our Ideal Outcome depends on an **untested causal assumption** (that outreach reduces doctor stigma). If our model predicts high-need counties accurately (`Model's Goal = PASS`) and the campaign fails to change stigma (`Ideal Outcome = FAIL`), separating the two tells us to fix the *campaign message*, not throw away a working ML model!

---

### Fuzzy Spot #3: Row Grain `(county_id, year)` & Temporal Data Leakage (`Year Y` $\rightarrow$ `Year Y+1`)
Imagine standing on **December 31, 2023**, deciding where to send the outreach van in **2024**:
* You **can** see everything that happened in `2023` (and `2022`, `2021`, ...). Those become your input features ($X$).
* You **cannot** see `2024` yet—because `2024` hasn't happened! Yet `2024`'s preventable hospitalization rate is what you are trying to predict ($y$).

Here is what **one single row** of our aggregated table in Phase 2a will look like conceptually:

| Row Grain Identifiers | Features ($X$) — Measured in **Year `Y` (`2023`)** | Target ($y$) — Measured in **Year `Y + 1` (`2024`)** |
| :--- | :--- | :--- |
| `county_id = C01`, `year = 2023` | `2023` enrollee count, `2023` `wellness_visit` share, `2023` `er_visits` per 1,000, `2023` `preventable_stays` per 1,000, etc. | **`2024`** `preventable_stays` per 1,000 enrollees |

* **What would Temporal Data Leakage look like?** Accidentally putting `2024` `er_visits` or `2024` `office_visits` into the features ($X$) when predicting `2024` `preventable_stays`. In training, the model would look wildly accurate ("cheating" with future `2024` ER visits!), and then crash in real life when future ER visits don't exist yet.

---

### Fuzzy Spot #4: Why `diabetes_on_record` & `hypertension_on_record` Undercount Disease (Ascertainment Bias)
Follow the real-world chain of events in a high-stigma community:
1. Seniors in Community A feel strong stigma about seeing doctors $\rightarrow$ they skip checkups (`wellness_visit == 0`).
2. Because nobody takes their blood pressure or orders bloodwork (`A1C`), their biological diabetes and hypertension **never get typed into a medical chart** $\rightarrow$ `diabetes_on_record == 0` and `hypertension_on_record == 0`.
3. Months later, untreated diabetes or hypertension lands them in the hospital with a preventable crisis (`preventable_stays >= 1`).

**Takeaway:** A low rate of `diabetes_on_record` paired with a **low `wellness_visit` share** does *not* necessarily mean a county is healthy—it can actually signal **hidden, undiagnosed disease**!

---

### Fuzzy Spot #5: `MAE` vs. `RMSE` & Optimizing vs. Diagnostic/Satisficing Metrics

#### 1. Why `RMSE` Isn't the Same as `MAE` (Order of Operations Matters!)
If you only had **1** county with an error of `-10`:
* $|{-10}| = 10$ (`MAE`)
* $\sqrt{(-10)^2} = \sqrt{100} = 10$ (`RMSE`) — identical for one row!

They diverge when you have **multiple** counties, because `RMSE` **averages the squared errors BEFORE taking the square root**:

| Model | County 1 Error | County 2 Error | `MAE` = $\frac{\|e_1\| + \|e_2\|}{2}$ | `MSE` = $\frac{e_1^2 + e_2^2}{2}$ | `RMSE` = $\sqrt{\text{MSE}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Model A** (steady small errors) | `5` | `5` | `(5 + 5) / 2 =` **`5.0`** | `(25 + 25) / 2 = 25` | $\sqrt{25} =$ **`5.00`** |
| **Model B** (one big outlier miss) | `0` | `10` | `(0 + 10) / 2 =` **`5.0`** | `(0 + 100) / 2 = 50` | $\sqrt{50} \approx$ **`7.07`** |

* **Why square (`MSE`)?** Squaring turns `10` into `100`, punishing large misses much harder than small ones.
* **Why take the square root (`RMSE`)?** `MSE = 50` is measured in *"squared stays per 1,000 squared"*, which makes no intuitive sense. Taking $\sqrt{50} \approx 7.07$ puts `RMSE` right back into **`preventable_stays per 1,000 enrollees`** so you can compare it directly next to `MAE = 5.0`!
* **Quick diagnostic trick:** `RMSE` is always $\ge$ `MAE`. When `RMSE` is much bigger than `MAE` (like `7.07` vs. `5.0`), you immediately know your model has big outlier errors on a subset of rows.

#### 2. Why Separate Metric Roles?
* **Optimizing Metric (`MAE`):** You need **one** tie-breaker metric to decide whether Model 2 beat Model 1. Because small counties like `C03` (`78` enrollees) jump by `~12.8 per 1,000` from a single random hospitalization, optimizing `MAE` keeps noisy small counties from dominating our model choice.
* **Diagnostic Metric (`RMSE`):** Watched alongside `MAE` to flag severe misses during error analysis.
* **Satisficing / Decision Check (`Top-3 Ranking Check`):** Even if `MAE` is low across all `58` counties, the outreach team only has budget for **~3 counties/year**—so we explicitly verify that our top 3 ranked counties hit genuine high-need areas better than a naive baseline.

---

## Part 3: Official Documentation & Focused Reading List

All technical claims above carry **High confidence** and can be verified directly in these sources:

1. **Project Data Dictionary (`data/outreach_person_year_dictionary.json`) — ~5 min read**
   * Focus on `designed_patterns` (lines 26–34), `definitions` (lines 35–41), and `caveats` (lines 42–48). Every domain rule—including the `Year Y` $\rightarrow$ `Year Y+1` leakage warning and recorded-diagnosis undercounting—is explicitly documented there.
2. **[Google: Introduction to ML Problem Framing — Framing an ML Problem](https://developers.google.com/machine-learning/problem-framing/framing) — ~10 min read**
   * Covers separating **Ideal Outcome** from **Model's Goal**, choosing **Model Output** (Regression vs. Classification), and defining **Success Metrics**.
3. **[Google: Rules of Machine Learning (Martin Zinkevich)](https://developers.google.com/machine-learning/guides/rules-of-ml) — ~5 min skim (Rules #1–#7)**
   * Read **Rule #2** (*"First, design and implement metrics"*) and **Rule #4** (*"Keep the first model simple and get the infrastructure right"*, which guides our upcoming Phase 2b baseline!).
4. **[scikit-learn User Guide: Regression Metrics (`mean_absolute_error` & `root_mean_squared_error`)](https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics) — ~10 min read**
   * Official mathematical formulas, outlier sensitivity explanations ($L_1$ vs. $L_2$ loss), and Python usage examples we will call in Phase 2b/2c.
5. **[Google ML Crash Course: Dividing Datasets](https://developers.google.com/machine-learning/crash-course/overfitting/dividing-datasets) — ~10 min read (Prep for Phase 2a Splitting)**
   * Helpful preview of why train/validation/test splits must avoid leakage before we design our temporal/county split in Phase 2a.
