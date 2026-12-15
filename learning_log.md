## Learning Log — 2026-11-23 (Phase 1b: Problem Framing — Session 1)

- **Lifecycle Stage:** Phase 1b (Problem Framing — In Progress; Phase 1a Complete)
- **What I Investigated:**
  - Loaded `data/outreach_person_year.csv` (720,878 rows, 15 columns) in `main.ipynb` and verified `preventable_stays` takes integer count values `[0, 1, 2, 3, 4]` at the person-year level.
  - Evaluated whether predicting `preventable_stays` for California outreach areas is Supervised Regression or Supervised Classification.
- **Key Takeaways & Corrections:**
  - **Supervised Regression vs. Multiclass Classification:** Having >2 values is not enough to make a task Regression (Multiclass Classification also has >2 categories). This is **Supervised Regression** because our area-level target (`next
  ￹year's preventable_stays per 1,000 enrollees`) is a continuous numerical quantity that lets us rank ~3 campaign areas and match equally high-need comparison areas.
  - **Row Grain:** You cannot remove `row_grain`; aggregating from person-year rows to area-year rows *changes* the grain and simplifies modeling to match the business decision unit.
  - **Rate Math (`per 1,000` vs. `%`):** Raw counts confound need with population size (e.g., 150 stays / 10,000 enrollees = 0.015 per person = 1.5% = 15 per 1,000, whereas 40 stays / 500 enrollees = 0.08 per person = 8.0% = 80 per 1,000).
  ￹Remember: `%` = per-1 rate × 100; `per 1,000` = per-1 rate × 1,000 (or `% × 10`).
- **Explicit Project Assumption Kept in Mind:**
  - The outreach campaign assumes information can change shared community stigma around seeing a doctor (untested by our data; out of modeling scope).
- **Open Question for Next Session:**
  - Should our primary geographic unit of analysis be `county_id` or `community_id`?

## Learning Log — 2026-11-24 (Phase 1b: Problem Framing — Session 2)

- **Lifecycle Stage:** Phase 1b (Problem Framing — Near Completion; Gate #1 drafted, Gate #2 next)
- **What I Investigated:**
  - Verified unique counts (`58` `county_id`s, `250` `community_id`s) and `2024` enrollee-size distributions in `main.ipynb` (`county_id`: min `78`, median `522`, max `10,800`; `community_id`: min `6`, 25th pct `83`, median `140`, max `3,427`).
  - Computed single-stay rate jumps (`1,000 * 1 / enrollees`): `+1` per 1,000 (`1,000` enrollees), `+50` per 1,000 (`20` enrollees), and `~+167` per 1,000 (`6` enrollees in `C37-03`).
- **Key Takeaways & Corrections:**
  - **When to Apply `per 1,000` (Target & Loss Alignment):** Convert to `per 1,000 enrollees` *before* training so regression loss doesn't prioritize raw-count errors in giant counties over severe rate crises in smaller areas.
  - **"Normalization" Disambiguation:** Within-row *rate normalization* (`per 1,000`) is safe before splitting; cross-row *feature scaling* (`MinMaxScaler`/`StandardScaler`) must be fit on `train` only after splitting to prevent data leakage.
  - **Identifier vs. Target Label (`y`):** `(county_id, year)` identifies the row grain; `next year's preventable_stays per 1,000 enrollees` is the continuous target label `y` (an *incidence rate*, not a percentage of people, since one person can have `0–4` stays).
  - **Small-Area Instability vs. MAUP:** Tiny `community_id`s (`min = 6`) swing wildly from random luck, so `county_id` is our primary unit of analysis. However, large counties (`max = 10,800`) can average out and mask struggling pockets inside them (**MAUP** — aggregation masking, not "moving the goalposts"), so we will check `community_id` in Phase 2c and still watch small-county noise (`C03` has `78` enrollees).
- **Next Steps for Session 3:**
  - Polish the 2 minor fixes on Gate #1 (MAUP = aggregation masking; `C03` small-county noise caveat) and draft Gate #2 (Supervised Regression framing + technical success-metrics table) to close Phase 1b.

## Learning Log — 2026-11-25 (Phase 1b Wrap-Up & Phase 2a Kickoff — Session 3)

- **Lifecycle Stage:** Phase 1b Complete $\rightarrow$ Phase 2a Kickoff (Data Preparation & Features — Step 1: County-Year Aggregation & Target Alignment)
- **What I Investigated & Completed:**
  - Drafted Gate #1 (geographic unit justification) and Gate #2 (Supervised Regression framing + technical success-metrics table), then used Step 2 of the Hint Ladder to finalize the complete Phase 1b reference artifact and unpack remaining fuzzy spots in `phase_1b_study_guide.md`.
- **Key Takeaways & Corrections:**
  - **MAUP (`Zonal` vs. `Scale / Aggregation Masking`):** "Gerrymandering" reflects MAUP's *zonal* effect; our primary concern when aggregating to `county_id` (`58` counties) is MAUP's *scale/aggregation* effect—large counties like `C50` (`10,800` enrollees) can average out and hide high-need pockets inside them, which we will check with `community_id` in Phase 2c while also watching small-county noise (`C03` has `78` enrollees $\rightarrow$ `~12.8 per 1,000` per stay).
  - **Ideal Outcome vs. Model's Goal:** A sortable list is a model output UX, not the Ideal Outcome. The **Ideal Outcome** is real-world impact (lifting Year-1 `wellness_visit` share by $\ge 10\%$ relative and reducing long-term preventable hospitalizations, resting on the **explicit untested assumption** that outreach shifts community doctor stigma), whereas the **Model's Goal** is predicting next year's `preventable_stays per 1,000 enrollees` for each `(county_id, year)` row.
  - **Temporal Data Leakage & Ascertainment Bias:** Features ($X$) must use only Year `Y` (or earlier) columns to predict Year `Y+1`'s target rate $y$. Also, `diabetes_on_record` and `hypertension_on_record` require a prior visit to get recorded, so high-stigma communities that skip care undercount true disease (**ascertainment bias**).
  - **`MAE` vs. `RMSE` vs. `Top-3 Ranking Check` (Zinkevich Rule #2):** `RMSE` averages squared errors *before* taking $\sqrt{\cdot}$, heavily penalizing outlier misses while returning to `stays per 1,000` units. We use `MAE` as our primary **optimizing** metric (robust to noisy small counties), `RMSE` as a **diagnostic** outlier check, and a **Top-3 Ranking Check** as our domain **satisficing/decision** check (~3 outreach areas/year).
- **Next Steps for Session 4 (Phase 2a — Step 1):**
  - Review `phase_1b_study_guide.md` and answer the two Phase 2a pre-aggregation prediction questions: (1) what happens to `year == 2025` rows when aligning Year `Y` features to Year `Y+1` target $y$, and (2) which columns aggregate via `mean` (`0/1` shares) vs. `1,000 * sum / enrollees` (count rates), plus how to summarize `age` and `sex`.


## Learning Log — 2026-11-29 (Phase 2a: County-Year Aggregation & Target Alignment — Session 4)

- **Lifecycle Stage:** Phase 2a — Data Preparation & Features (Step 1 Complete; Step 2 Chronological Splitting Next)
- **What I Built & Verified in `main.ipynb`:**
  - Encoded `sex` via `pd.get_dummies` (`sex_F` $\rightarrow$ `female_share`) and aggregated `720,878` person-year rows into `county_df` (`696` county-year rows $\times$ `14` columns) using `groupby(["county_id", "year"], as_index=False).agg(...)`.
  - Sorted explicitly by `["county_id", "year"]` and created `target_stays_per_1000` using `groupby("county_id")["preventable_stays_per_1000"].shift(-1)`, verifying `58` `NaN` targets (all from `year == 2025`).
  - Split `county_df` into `modeling_df` (`year < 2025`, `638` rows, `0` missing values) and `inference_2025_df` (`year == 2025`, `58` rows set aside for predicting `2026` outreach).
- **Key Takeaways & Corrections:**
  - **`Split-Apply-Combine` & Named Aggregation:** `df.groupby(...)` only creates a lazy `DataFrameGroupBy` recipe; chaining `.agg(new_col=("col", "func"))` collapses groups into a `DataFrame`. Inside `.agg()`, count string IDs (`"count"`, not `"sum"`), keep only one binary dummy (`sex_F`) to avoid collinearity, and compute `1,000 * sum / enrollees` *after* `.agg()` returns a `DataFrame`.
  - **Grouped `.shift(-1)` Prevents Cross-Entity Contamination:** Calling `.shift(-1)` without `groupby("county_id")` would make County `C01`'s `2025` row steal County `C02`'s `2014` hospitalization rate as its target. Grouping by `county_id` cleanly assigns `NaN` to each county's final year (`2025`).
  - **Sample Size vs. Concept Drift (`2014` vs. Last `3–5` Years):** Fewer recent years reduce *concept drift* when healthcare changes, whereas more years (`638` total labeled rows = `58` rows/year) stabilize noisy small-county rates and shared flu-year shocks. Start with full history (Zinkevich Rule #4), then test shorter windows on the Validation set.
  - **Why `stratify` inside `train_test_split` Doesn't Fix Temporal Data:** `stratify` preserves categorical proportions across random splits (and raises a `ValueError` on continuous `y`), which still mixes past, future, and shared flu-shock years across `train` and `test`. Instead, slice chronologically by `year` (`past` $\rightarrow$ `train`, `recent` $\rightarrow$ `val`, `latest labeled year` $\rightarrow$ `test`).
- **Next Steps for Session 5 (Phase 2a Step 2 $\rightarrow$ Phase 2b Saved Model):**
  - Choose chronological `year` cutoffs for `train_df`, `val_df`, and `test_df` across `2014–2024`, predict their exact row counts, and separate feature columns $X$ from identifiers (`county_id`, `year`) and target $y$ (`target_stays_per_1000`) to train and save our baseline regression model.


## Learning Log — 2026-11-30 (Phase 2a Wrap-Up: Chronological Splitting, Column Roles & Feature Scaling — Session 5)

- **Lifecycle Stage:** Phase 2a Complete $\rightarrow$ Phase 2b Kickoff (Modeling — First Supervised Regression Model Next)
- **What I Built & Verified in `main.ipynb`:**
  - Chronologically split `modeling_df` (`638` rows across `2014–2024`) using an `8 / 2 / 1` year split: `train_df` (`2014–2021`, `(464, 15)`), `val_df` (`2022–2023`, `(116, 15)`), and `test_df` (`2024`, `(58, 15)`), verifying `.unique()` years and exact row conservation (`464 + 116 + 58 = 638`).
  - Partitioned the `15` columns into `meta_cols` (`["county_id", "year", "enrollees"]`), `target_col` (`"target_stays_per_1000"`), and `feature_cols` (`11` predictors), then sliced `X_train`/`y_train`, `X_val`/`y_val`, and `X_test`/`y_test` via vertical pandas column indexing.
  - Standardized features using `StandardScaler` (`.fit_transform(X_train)` and `.transform()` on `X_val` and `X_test`), verifying `X_train_scaled` column means (`0.0`) and standard deviations (`1.0`).
- **Key Takeaways & Corrections:**
  - **Validation Set Variance vs. Sample Size (`8 / 2 / 1` vs. `9 / 1 / 1` Years):** Holding out `2` validation years (`2022–2023`, `~18.2%`) instead of `1` year reduces evaluation variance from single-year macro flu shocks while retaining `~72.7%` of data (`464` rows) for training, and preserves a production-realistic `1`-year `test_df` (`2024` $\rightarrow$ predicting `2025` Top-3 counties). Also verified **Label Horizon Alignment**: `2022` predicts `2023` stays, which are already known before `2023` predicts `2024` stays.
  - **Entity Identifier (`county_id`) vs. Target Label (`target_stays_per_1000`):** Our Supervised Regression model does *not* predict `county_id` (which would be 58-class classification). Every row already identifies its `(county_id, year)`; the model predicts a continuous rate $\hat{y}$ (`target_stays_per_1000`), and we sort the `58` rows by $\hat{y}$ descending to read off the Top-3 `county_id`s. Keeping `county_id`, `year`, and `enrollees` out of $X$ avoids **Identifier Memorization**, **Spurious Linear Extrapolation**, and **Population-Scale Confounding**, while keeping `enrollees` handy for Phase 2c small-county error checks.
  - **Autoregressive (Lag-1) Feature vs. Temporal Leakage:** Keeping `preventable_stays_per_1000` (Year $Y$'s completed hospitalization rate) inside $X$ to predict `target_stays_per_1000` (Year $Y+1$'s unknown rate) is **100% legal**, not leakage—on January 1 of Year $Y+1$, all Year $Y$ stays have already occurred, making this autoregressive lag feature a strong, valid signal of persistent county need.
  - **Horizontal Row Splitting vs. Vertical Column Indexing & `1D` `Series` Shape:** `train_test_split` splits rows horizontally (which would reshuffle our chronological split); once `train_df`/`val_df`/`test_df` exist, bracket indexing selects `X` (`df[feature_cols]`, 2D `(464, 11)`) and `y` (`df[target_col]`, 1D `Series` `(464,)` rather than 2D `(464, 1)`—matching what scikit-learn expects for `y`).
  - **Why Scale $X$ (`.fit_transform` vs. `.transform`) & Leave $y$ Unscaled:** Unregularized OLS (`LinearRegression`) predictions don't change when $X$ is scaled; we standardize $X$ so feature weights (`coef_`) are comparable per 1-SD shift and so regularized models (`Ridge`/`Lasso`) penalize features fairly. Fitting `StandardScaler` on `X_train` only prevents **Preprocessing Leakage**, while leaving $y$ unscaled keeps `MAE` and `RMSE` directly interpretable in `preventable stays per 1,000 enrollees`.
- **Next Steps for Session 6 (Phase 2b — Modeling):**
  - Review `phase_2_study_guide.md`, jump straight into training our first simple Supervised Regression model (`LinearRegression` from `sklearn.linear_model`) on `(X_train_scaled, y_train)` (skipping the standalone zero-ML baseline per time-conscious preference), evaluate `MAE`, `RMSE`, and the `Top-3 Ranking Check` on `val_df`, log our experiment run, and save our trained model + scaler artifact.


## Learning Log — 2026-12-02 (Phase 2b: Baseline Linear Regression & Validation Ranking Check — Session 6)

- **Lifecycle Stage:** Phase 2b — Modeling (Steps 1a & 1b Complete; Step 1c Coefficient Inspection, Experiment Logging & Model Saving Next)
- **What I Built & Verified in `main.ipynb`:**
  - Fit `LinearRegression()` on `(X_train_scaled, y_train)` (`464` rows, `11` features) and verified `len(model.coef_) == 11` and `model.intercept_ == 30.1701774357692 == y_train.mean()`.
  - Generated validation predictions `y_val_pred = model.predict(X_val_scaled)` (`116` rows across `2022–2023`) and computed validation `MAE = 7.1414` and `RMSE = 9.2268` preventable stays per 1,000 enrollees.
  - Assembled `val_results` (`county_id`, `year`, `enrollees`, `actual_stays_per_1000`, `pred_stays_per_1000`) and ran our annual `Top-3 Ranking Check` (`Overlap@3` / `Precision@3`) separately for `2022` (`0/3` exact overlap) and `2023` (`1/3` overlap: `C58`).
- **Key Takeaways & Corrections:**
  - **`.fit(X, y)` vs. `.predict(X)` & Grading (`metric(y_true, y_pred)`):** `.fit()` takes training questions *and* training answers `(X_train_scaled, y_train)` (never pass validation data into `.fit()`—that leaks validation into training). In Python, `.predict(X_val_scaled)` means *"predict from clues"*—it never sees `y_val`, which is why inference also works on `inference_2025_df` where `2026` labels don't exist yet. We only pull `y_val` out afterward to grade `y_val_pred`.
  - **Why `model.intercept_ == y_train.mean()` on Standardized Features:** Because `StandardScaler` centered every training feature to mean `0.0`, an "average training county" has $z_1 = \dots = z_{11} = 0$, leaving $\hat{y} = b = \bar{y}_{\text{train}}$ (`~30.17` stays per 1,000).
  - **Interpreting Regression `MAE` vs. `RMSE` (Never Call `1 - MAE/mean` "% Accuracy"):** "Accuracy" strictly measures exact categorical matches in Classification. In Regression, `MAE = 7.14` means predictions miss by an average of `~7.14` preventable stays per 1,000 enrollees (`~23.7%` Normalized MAE relative to `30.17`). `RMSE` (`9.23`) lands higher than `MAE` (`7.14`) because squaring errors before averaging heavily penalizes large outlier misses—especially in noisy small counties (`C31` with `160` enrollees missed by `~27.7`, whereas `C47` with `3,990` enrollees missed by `~2.5` — Law of Large Numbers).
  - **Pandas Direct Assignment, Separate Top-3 Sorts, & Extremes vs. Population Average:** Assign vectors directly (`val_results["col"] = y_val`) rather than `val_df[y_val]` (which triggers a `KeyError` searching for float values as column names), and sort `pred_stays_per_1000` and `actual_stays_per_1000` in two separate `.sort_values()` calls (passing `by=[col1, col2]` only uses `col2` to break exact ties). Even with `0/3` (`2022`) and `1/3` (`2023`) exact Top-3 overlap, `5/6` predicted Top-3 picks had genuinely **above-average** actual hospitalization rates (`33.3–38.9` vs. `30.17` statewide mean); meanwhile, `C35` (`~190` enrollees) hit Actual Top-3 twice (`47.62`, `43.96`) despite low predictions (`26.53`, `29.87`)—flagged for Phase 2c error analysis.
  - **Coefficient Sign Direction (`+` vs. `-`) When $y$ Is an Undesirable Outcome:** Because $y$ is preventable hospital stays, a **negative (`-`)** weight means more of that feature predicts *fewer* hospitalizations next year (expected for preventive `wellness_visit`), whereas a **positive (`+`)** weight means more of that feature predicts *more* hospitalizations next year (expected for acute burden like `preventable_stays_per_1000` or `er_visits_per_1000`).
- **Next Steps for Session 7 (Phase 2b Step 1c–1d $\rightarrow$ Candidate Model #2):**
  - Build and inspect `coef_df` (`feature_cols` paired with `model.coef_`, sorted descending) in `main.ipynb` to test our corrected `+`/`-` sign predictions, log Run #1 (`LinearRegression`) in an experiment-tracking table, save `(scaler, model, feature_cols)` with `joblib`, and evaluate whether regularization (`Ridge`) or a nonlinear candidate is warranted next.


## Learning Log — 2026-12-03 (Phase 2b: Baseline Coefficient Inspection & Zero-ML Scoreboard Floor — Session 7)

- **Lifecycle Stage:** Phase 2b — Modeling (Step 1c Complete; Step 1d Naive Benchmark Cell Added in `main.ipynb` — Train/Val Generalization Check, Experiment Logging & Model Artifact Saving Next)
- **What I Built & Verified in `main.ipynb`:**
  - Built `weights_df` (Cell 25) pairing all `11` standardized `feature_cols` with `model.coef_` sorted descending (`er_visits_per_1000: +1.7642`, `office_visits_per_1000: +0.7060`, `diabetes_on_record: +0.6773`, `hypertension_on_record: +0.4015`, `preventable_stays_per_1000: +0.3857`, `mean_age: +0.3215`, `female_share: +0.2708`, `other_stays_per_1000: -0.0028`, `died_this_year: -0.7339`, `urgentcare_visits_per_1000: -1.1171`, `wellness_visit: -4.0996`), expanded **Fuzzy Spot #10** in `phase_2_study_guide.md`, and transitioned from the CLI to the VS Code Antigravity Extension.
  - Added the zero-ML Naive Benchmark cell (`DummyRegressor(strategy="mean")` + `Persistence: next year's rate = this year's rate`) to `main.ipynb` as the scoreboard floor for comparing ML models.
- **Key Takeaways & Corrections:**
  - **Sign (`+`/`-`) vs. Magnitude (`|w_j|`) & Multiplication (`w_j * z_j`):** `+` and `-` have no moral "good/bad" meaning—`+` moves feature and predicted stays together (tandem pedals), while `-` moves them in opposite directions (seesaw). Sorting descending puts `-4.10` at the bottom, which is an illusion of weakness: strength is distance from `0` (`|-4.10| = 4.10`, more than `2x` stronger than `+1.76`). When a high-stigma county is `1 SD` *below* average on checkups (`z = -1.0`), `(-4.10) * (-1.0) = +4.10` pushes predicted hospitalizations *up*.
  - **Ascertainment Bias on `diabetes_on_record` (`+0.68`) & `hypertension_on_record` (`+0.40`):** Because diagnoses require a prior doctor visit to get recorded, enrollees in care-avoidant counties remain undiagnosed (`0`) until an acute crisis lands them in the hospital—dampening the observed weights on `*_on_record`.
  - **Multicollinearity (Credit Splitting) & Leading-Indicator Signal (`er_visits_per_1000` `+1.76` vs. `preventable_stays_per_1000` `+0.39`):** Routine `wellness_visit`s are *not* inside `er_visits`; rather, emergency-admitted `preventable_stays` are counted inside `er_visits`. In OLS (`LinearRegression`), correlated predictors split weight rather than double-counting, and `er_visits_per_1000` (`~400/1,000` vs. `~30/1,000`) also captures same-day "near-miss" ER trips with far less small-county noise.
  - **Input Feature (`X`) vs. Target Label (`y`) & Domain Alignment:** `wellness_visit` is an **input feature (`X`)** (Year-1 routine-care behavior), never a "label"; `target_stays_per_1000` is our **target label (`y`)** (long-term health outcome). Historical data cannot prove outreach changes stigma (Arrow A), but `wellness_visit = -4.10` confirms low routine-care rates strongly predict higher next-year hospitalizations (Arrow B)—whereas `~0.0` would have been a Phase 1a red flag.
  - **Why `DummyRegressor("mean")` Needs a Persistence Companion:** Predicting a flat `30.17` creates a 58-way tie (`N/A` on `Top-3`), whereas `Persistence` (`this year's rate = next year's rate`) evaluates `MAE`, `RMSE`, and `Top-3` while exposing year-to-year small-county noise (**Regression to the Mean**).
- **Next Steps for Session 8 (Phase 2b Step 1d $\rightarrow$ Candidate ML Model #2):**
  - Run the Naive Benchmark cell in `main.ipynb`, compute `LinearRegression` `train_mae` and `train_rmse` (`model.predict(X_train_scaled)`) to check for overfitting vs. underfitting, log Run #0 + Run #1 into `experiments_df`, save `{"scaler": scaler, "model": model, "feature_cols": feature_cols}` with `joblib.dump`, and choose/train Candidate ML Model #2 (`Ridge` vs. tree-based regressor).


## Learning Log — 2026-12-04 (Phase 2b & 2c Completion: Candidate ML Comparison, Holdout Test, Equity/MAUP Audits & Saved Pipeline — Session 8)

- **Lifecycle Stage:** **Project Complete** (`Phases 1a, 1b, 2a, 2b & 2c` Closed; Production Pipeline Saved at `model/outreach_model.joblib` & Stakeholder Presentation Ready in `main.ipynb`)
- **What Was Built, Executed & Verified in `main.ipynb`:**
  - Executed the Zero-ML Scoreboard Floor (`DummyRegressor(strategy="mean")`: `Val MAE = 7.5645`, `Val RMSE = 9.6488`, `Top-3 = N/A`; `Persistence`: `Val MAE = 8.5267`, `Val RMSE = 11.9773`, `Top-3 = 0/3` in `2022`, `1/3` in `2023`) and compared three Supervised ML models in `experiments_df`:
    1. **`RidgeCV` (`L2`, `alpha = 100.0`) — Champion Model:** `Train MAE = 6.4810`, **`Val MAE = 7.1150`**, `Val RMSE = 9.3251` (`0/3` in `2022`, `1/3` in `2023`).
    2. **`LinearRegression` (OLS):** `Train MAE = 6.3993`, `Val MAE = 7.1414`, `Val RMSE = 9.2268`.
    3. **`RandomForestRegressor` (`200` trees, `max_depth=4`, `min_samples_leaf=5`):** `Train MAE = 5.6095`, `Val MAE = 7.5631`, `Val RMSE = 9.7485`.
  - Evaluated the winning `RidgeCV` model once on the untouched **`2024` Holdout Test Set** (predicting `2025` stays): **`Test MAE = 7.01`** (`7.0082`), **`Test RMSE = 9.21`** (`9.2088`), `1/3` exact Top-3 overlap (`C21` at `54.42` actual stays/1,000), with Top-3 picks (`C58`, `C08`, `C21`) averaging **`43.30` actual stays/1,000** vs. **`30.96` statewide average** (`+40%` higher true need).
  - Completed **Phase 2c Error, Subgroup Equity & MAUP Audits** (`2022–2024` out-of-sample) and added concise 2-minute presentation Markdown overviews plus a non-technical Stakeholder Explanatory Appendix.
  - Refit an end-to-end `sklearn.pipeline.Pipeline` (`StandardScaler` + `RidgeCV`) on all `638` labeled county-years (`2014–2024`), saved **`model/outreach_model.joblib`** (`1,869` bytes) and **`model/model_metadata.json`**, reloaded from disk, and scored `inference_2025_df` to recommend **`2026` Campaign Counties (`#1 C17`, `#2 C21`, `#3 C08`)** and **Matched Comparison Counties (`#4 C15`, `#5 C51`, `#6 C58`)**.
- **Key Takeaways & End-to-End Lessons:**
  - **Why `RidgeCV` (`L2`) Beat Both OLS and Random Forest:** Shrinking correlated utilization weights (`alpha = 100.0`) reduced variance from multicollinearity (`Val MAE: 7.1150` vs. `7.1414`), whereas even a depth-capped `RandomForestRegressor` mildly overfit our `464` noisy county-year training rows (`Train MAE = 5.61` vs. `Val MAE = 7.56`). Meanwhile, `Persistence` (`Val MAE = 8.53`) lost badly by chasing single-year small-county spikes (**Regression to the Mean**).
  - **Subgroup Equity & Care-Access Protection:** Across age, sex-share, and low-checkup (`<25th` percentile) slices, `Actual - Pred` signed gaps stayed `<= 0` (`-0.53` on older counties; `-3.28` on care-avoidant counties, predicting `35.35` vs. `32.07` actual)—confirming care-avoidant communities are prioritized rather than penalized by ascertainment bias on recorded diagnoses.
  - **MAUP Hidden-Pocket Complement:** Scanning `2025` communities (`>=100` enrollees) surfaced local pockets running `+27` to `+34` stays/1,000 above their parent county averages (e.g., `C55-01` at `84.75`, `C51-02` at `77.67` with only `24%` checkups, and `C49-01` at `70.80` inside `6,050`-enrollee `C49`), showing how community spot-checks complement county-level selection.
  - **Production `Pipeline` & Causal Humility:** Bundling `StandardScaler` + `RidgeCV` inside `Pipeline` guarantees raw county DataFrames (`loaded_model.feature_names_in_`) are scaled identically at inference without training-serving skew—while keeping explicit that synthetic/observational data cannot validate **Arrow A** (whether outreach shifts cultural doctor stigma), which requires Year-1 tracking (`>=10%` checkup lift in `#1–#3` vs. `#4–#6`).
