# Phase 2 Complete Reference & Study Guide: Data Preparation, Modeling, Evaluation & Production Pipeline

**Created:** 2026-11-30 (End of Session 5) | **Last Updated:** 2026-12-04 (Session 8 — Project Complete)  
**Purpose:** Complete end-to-end technical reference and interview study guide covering **Phase 2a** (data preparation, splitting, scaling), **Phase 2b** (naive baselines, `LinearRegression`, `RidgeCV`, `RandomForestRegressor`, experiment tracking), and **Phase 2c** (`2024` holdout test, small-county variance, fairness/equity checks, MAUP sensitivity, and `model/outreach_model.joblib` deployment) in `main.ipynb`.

---

## Part 1: Phase 2a Pipeline Reference (What You Built in `main.ipynb`)

Here is the end-to-end data flow from raw person-year records to leak-free, standardized matrices ready for `.fit()`:

| Step | Input $\rightarrow$ Output | Shape | Core Logic & Why |
| :--- | :--- | :--- | :--- |
| **1. Encode & Aggregate** | `df` $\rightarrow$ `county_df` | `(720878, 15)` $\rightarrow$ `(696, 14)` | `pd.get_dummies(df, columns=["sex"])` keeping only `sex_F` (`female_share`) to avoid dummy collinearity; `groupby(["county_id", "year"], as_index=False).agg(...)` using `"count"` for `enrollees`, `"mean"` for `age` and `0/1` flags, and `1000 * sum / enrollees` for the `5` visit/stay count columns. |
| **2. Align Next-Year Target** | `county_df` $\rightarrow$ `county_df` (+ target) | `(696, 14)` $\rightarrow$ `(696, 15)` | Sort by `["county_id", "year"]`, then `groupby("county_id")["preventable_stays_per_1000"].shift(-1)` so Year $Y$'s row predicts Year $Y+1$'s rate without cross-county boundary contamination (`58` `NaN`s in `2025`). |
| **3. Separate Unlabeled `2025`** | `county_df` $\rightarrow$ `modeling_df` + `inference_2025_df` | `(638, 15)` + `(58, 15)` | `year < 2025` has known labels (`0` nulls) for training/evaluation; `year == 2025` is held aside to predict `2026` outreach priorities after evaluation. |
| **4. Chronological `8 / 2 / 1` Split** | `modeling_df` $\rightarrow$ `train_df`, `val_df`, `test_df` | `(464, 15)`, `(116, 15)`, `(58, 15)` | `train`: `2014–2021` (`~72.7%`), `val`: `2022–2023` (`~18.2%`, 2 flu transitions to reduce validation variance), `test`: `2024` (`~9.1%`, 1 annual Top-3 decision cycle). |
| **5. Partition Columns (`X`, `y`, Metadata)** | `*_df` $\rightarrow$ `X_*` & `y_*` | `X_train`: `(464, 11)`<br>`y_train`: `(464,)` | Hold `meta_cols = ["county_id", "year", "enrollees"]` aside; slice `11` predictors into 2D `X_*` DataFrames and `"target_stays_per_1000"` into 1D `y_*` Series. |
| **6. Standardize Features** | `X_*` $\rightarrow$ `X_*_scaled` | `(464, 11)`, `(116, 11)`, `(58, 11)` | `StandardScaler().fit_transform(X_train)` freezes `2014–2021` means/stds (`mean = 0`, `std = 1`); `.transform(X_val)` and `.transform(X_test)` apply those frozen stats without peeking at future data. |

---

## Part 2: Plain-English Deep Dive on Phase 2a's Tricky Spots

### Fuzzy Spot #1: Why `.shift(-1)` Must Follow `sort_values` + `groupby("county_id")`
Suppose we did **not** group by `county_id` before calling `.shift(-1)`—watch what happens right where County `C01` ends (`2025`) and County `C02` begins (`2014`):

| Row | `county_id` | `year` | `preventable_stays_per_1000` | Ungrouped `.shift(-1)` (**BUG!**) | Grouped `.shift(-1)` (**CORRECT**) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `10` | `C01` | `2024` | `30.46` | `31.09` (`C01` in `2025`) | `31.09` (`C01` in `2025`) |
| `11` | `C01` | `2025` | `31.09` | **`28.67` (`C02` in `2014`!)** | **`NaN`** (no `2026` data yet) |
| `12` | `C02` | `2014` | `28.67` | `25.13` (`C02` in `2015`) | `25.13` (`C02` in `2015`) |

* **Named Concept — Cross-Entity Contamination:** Without `groupby("county_id")`, pandas blindly grabs the next physical row in the table, making `C01`'s `2025` row pretend that `C02`'s `2014` hospital rate is its future! Sorting by `["county_id", "year"]` and grouping by `"county_id"` walls off each county into its own timeline.

---

### Fuzzy Spot #2: Chronological Splitting, Label Horizons & Validation Variance
1. **Why `train_test_split` (even with `stratify`) breaks temporal panel data:**
   * Random splitting puts some counties from `2020` (a severe respiratory spike year) into `train` and other counties from `2020` into `test`, *and* puts `2023` rows into `train` to predict `2016` rows in `test`. The model gets to peek at the future and shared macro flu shocks!
2. **Why `train <= 2021` and `val in [2022, 2023]` has zero boundary leakage (*Label Horizon Alignment*):**
   * Look at the last training year (`year == 2021`): its features come from `2021`, and its `target_stays_per_1000` comes from **`2022`**.
   * Look at the first validation year (`year == 2022`): its features come from `2022`, and its `target_stays_per_1000` comes from **`2023`**.
   * Standing on January 1, `2023`, all of `2022` is finished—meaning every single label in `train_df` (`2014–2021`) has already occurred before `val_df`'s first target (`2023` stays) begins!
3. **Why `2` validation years (`2022–2023`) beat `1` validation year (`2023`):**
   * Because bad flu years shift pneumonia stays everywhere, judging models on a single `58`-row year risks tuning to a lucky/unlucky flu season (**evaluation variance**). Two validation years test two separate annual transitions while keeping `test_df` (`2024`) as a clean 1-year simulation of our annual outreach decision.

---

### Fuzzy Spot #3: Entity Identifier (`county_id`) vs. Continuous Target Label (`target_stays_per_1000`)
It is very easy to think *"Our business goal is to find the Top 3 counties, so `county_id` must be our target label!"* Here is why that mental model trips you up—and how Supervised Regression actually solves ranking:

* **If `county_id` were the target $y$:** That would be **58-class classification** (like classifying a photo as `"cat"`, `"dog"`, ..., `"C58"`), which makes no sense here because **we already know which county every row belongs to** before running the model!
* **How Supervised Regression produces our Top-3 counties:**

| Metadata Held Aside (`meta_cols`) | Scaled Features Fed to Model (`X_test_scaled`) | Model Output ($\hat{y}$ — Predicted `2025` Stays per 1,000) | Post-Prediction Action |
| :--- | :--- | :---: | :--- |
| `county_id = C14`, `year = 2024` | `[z_1, z_2, ..., z_11]` | **`64.2`** | **Rank #1 $\rightarrow$ Outreach!** |
| `county_id = C39`, `year = 2024` | `[z_1, z_2, ..., z_11]` | **`61.8`** | **Rank #2 $\rightarrow$ Outreach!** |
| `county_id = C08`, `year = 2024` | `[z_1, z_2, ..., z_11]` | **`59.5`** | **Rank #3 $\rightarrow$ Outreach!** |
| ... (`55` other counties) | ... | `...` | Scheduled later / not selected |

* **Why we also excluded `county_id`, `year`, and `enrollees` from $X$ in our first model:**
  * **`county_id`:** One-hot encoding `58` counties creates `57` dummy columns on `464` training rows, letting the model **memorize county IDs** instead of testing whether observable health/visit rates explain risk.
  * **`year`:** Passing `2014..2021` as a number forces **spurious linear extrapolation** (assuming stays climb or fall in a straight line forever).
  * **`enrollees`:** Our features and target are already rates **per 1,000 enrollees**; holding raw population (`78` to `10,800`) in `meta_cols` prevents **population-scale confounding** and saves it for checking small-county noise in Phase 2c.

---

### Fuzzy Spot #4: Why `preventable_stays_per_1000` in $X$ Is NOT Data Leakage
* **The Fear:** *"Wait—we built `target_stays_per_1000` from `preventable_stays_per_1000`! Isn't keeping `preventable_stays_per_1000` in $X$ cheating?"*
* **The Calendar Test (January 1, 2026):**
  * On **January 1, 2026**, you pull `inference_2025_df` (`year == 2025`) to pick counties for the `2026` outreach campaign.
  * In that `2025` row, `preventable_stays_per_1000` counts hospital stays from **Jan 1 – Dec 31, `2025`**—which is **in the past**! You genuinely have that number in hand on January 1, `2026`.
  * Meanwhile, `target_stays_per_1000` for that `2025` row is **Jan 1 – Dec 31, `2026`**—which hasn't happened yet (`NaN`).
* **Named Concept — Autoregressive (Lag-1) Feature:** Using period $Y$'s observed rate ($y_Y$) as an input feature to predict period $Y+1$'s rate ($y_{Y+1}$) is standard, leak-free practice. Because counties have lasting chronic-disease patterns and hidden admission quirks (`outreach_person_year_dictionary.json`), last year's rate is usually one of the strongest legal predictors of next year's rate!

---

### Fuzzy Spot #5: Horizontal Row Splits vs. Vertical Column Indexing & `(464,)` vs. `(464, 1)`
1. **Why we didn't call `train_test_split`:**
   * `train_test_split` cuts a table **horizontally** (randomly splitting rows). Because you already sliced rows chronologically by `year` into `train_df`, `val_df`, and `test_df`, all you needed was **vertical column selection** (`train_df[feature_cols]` and `train_df[target_col]`).
2. **Single brackets vs. double brackets in pandas:**
   * `train_df[feature_cols]` (passing a `list` of `11` column names) $\rightarrow$ **2D `DataFrame`**, `.shape == (464, 11)`.
   * `train_df["target_stays_per_1000"]` (passing a **single string**) $\rightarrow$ **1D `Series`**, `.shape == (464,)` (notice the trailing comma—only 1 dimension!).
   * `train_df[["target_stays_per_1000"]]` (passing a **1-item list**) $\rightarrow$ **2D `DataFrame`**, `.shape == (464, 1)`.
   * Scikit-learn regression models expect `X` to be 2D `(n_samples, n_features)` and `y` to be 1D `(n_samples,)`—so `(464,)` is the exact shape we want!

---

### Fuzzy Spot #6: What `StandardScaler` Actually Does (and Doesn't Do)
For each feature column $j$, `StandardScaler` computes a **z-score** using **training-set** statistics only:
$$z_j = \frac{x_j - \mu_{\text{train}, j}}{\sigma_{\text{train}, j}}$$
* **`.fit_transform(X_train)`:** Calculates and saves $\mu_{\text{train}}$ and $\sigma_{\text{train}}$ from `2014–2021` (`scaler.mean_` and `scaler.scale_`), then transforms `X_train` so every column has mean `0` and standard deviation `1`.
* **`.transform(X_val)` & `.transform(X_test)`:** Subtracts **`X_train`'s** $\mu_{\text{train}}$ and divides by **`X_train`'s** $\sigma_{\text{train}}$ without recomputing means/stds on `2022–2024` (**preventing preprocessing leakage**). Note: `X_val_scaled` means will be *close* to `0`, not exact `0.000000`, because `2022–2023` differs slightly from `2014–2021`!
* **Important interview nuance — Why scale $X$ in linear models?**
  * Unregularized `LinearRegression` (Ordinary Least Squares) actually gives the **exact same predictions $\hat{y}$** with or without scaling $X$!
  * We scale $X$ for two practical reasons:
    1. **Direct weight comparison (`model.coef_`):** When every feature is measured in standard deviations (`std = 1`), comparing `w_j` values directly tells us which feature moves predicted stays per 1,000 the most for a typical `1-SD` shift.
    2. **Fair regularization (`Ridge` / `Lasso`):** Regularized models penalize large weights ($\alpha \sum w_j^2$); without scaling, small-unit features (`died_this_year` $\approx 0.04$) get crushed unfairly compared to large-unit features (`office_visits_per_1000` $\approx 1,000$).
* **Why leave `y` unscaled?** Keeping `y` in original `preventable stays per 1,000 enrollees` units means $\hat{y}$, `MAE`, and `RMSE` stay directly readable in real healthcare terms without needing `.inverse_transform()`.

---

## Part 3: Phase 2b Deep Dive — Baseline `LinearRegression` & Session 6 Tricky Spots

In Session 6, you trained our first Supervised Machine Learning model (**[`LinearRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)**, per **Zinkevich Rule #4**: *"Keep the first model simple and get the infrastructure right"*) and evaluated it on `val_df` (`2022–2023`):
* **`len(model.coef_) == 11`** (one weight $w_j$ per standardized feature in `feature_cols`)
* **`model.intercept_ == 30.170177... == y_train.mean()`** (because an "average training county" has $z_1 = \dots = z_{11} = 0$, leaving $\hat{y} = b = \bar{y}_{\text{train}}$)
* **Validation `MAE = 7.1414`** and **`RMSE = 9.2268`** preventable stays per 1,000 enrollees
* **Validation `Top-3 Ranking Check` (`Overlap@3`):** `0/3` exact overlap in `2022`, `1/3` (`C58`) in `2023` — while `5/6` predicted Top-3 picks had genuinely above-average actual hospitalization rates (`33.3–38.9` vs. `30.17` statewide mean).

---

### Fuzzy Spot #7: The "English vs. Python" Trap in `.fit()`, `.predict()`, and Metric Grading
In English we say *"predict the target `y`,"* which makes it tempting to pass `y_val` into `model.predict(y_val)`—or pass `X_val_scaled` into `model.fit(...)`. Remember the **Teacher / Student Exam** separation:

| Step | Code | What Goes In / Comes Out | Why |
| :--- | :--- | :--- | :--- |
| **1. Study Flashcards (Train Only)** | `model.fit(X_train_scaled, y_train)` | **In:** `464` training clue rows + `464` training answers | Passing `X_val_scaled` here would cause **Validation Data Leakage** (and row-length `ValueError`). |
| **2. Take Practice Quiz** | `y_val_pred = model.predict(X_val_scaled)` | **In:** `116` validation clue rows (`X_val_scaled`)<br>**Out:** `116` guessed rates (`y_val_pred`) | `.predict(...)` really means `predict_from_clues(...)`! It **never** sees `y_val`—which is also why `inference_2025_df` works cleanly when `2026` answers don't exist yet! |
| **3. Grade the Quiz** | `mean_absolute_error(y_val, y_val_pred)` | **In:** Teacher's answer key (`y_val`) + Student's guesses (`y_val_pred`) | Scikit-learn metrics always use the `(y_true, y_pred)` order. |

---

### Fuzzy Spot #8: Why Never to Call `1 - MAE/mean` "% Accuracy" + Why `RMSE` (`9.23`) > `MAE` (`7.14`)
1. **Regression Relative Error vs. Classification Accuracy:**
   * In ML, **"Accuracy"** strictly means exact categorical match rate (`y == y_pred`) in **Classification**. Never say *"Our regression model is `77%` accurate"* (`1 - 7.14 / 30.17`), or interviewers will think you built a classifier!
   * **Interview-ready phrasing:** *"An `MAE` of `7.14` means our predictions miss by an average of `7.14` preventable stays per 1,000 enrollees (roughly `24%` of a typical county's `~30.17` rate)."* Also remember `7.14` is an **average** ($\pm$): big counties (`C47`, `3,990` enrollees) missed by just `~2.5`, while tiny noisy counties (`C31`, `160` enrollees) missed by `~27.7` (**Law of Large Numbers**).
2. **Quadratic Outlier Penalty in `RMSE`:**
   * `RMSE` doesn't look at the `enrollees` column directly; instead, it **squares each error before averaging** ($2.5^2 = 6.25$, whereas $27.7^2 = 767.3!$). Those huge squared errors in noisy small counties pull `RMSE` (`9.23`) noticeably above `MAE` (`7.14`).

---

### Fuzzy Spot #9: Two Pandas Traps + Reading `Overlap@3` Against the Statewide Mean
1. **`val_results["col"] = y_val` (Direct Vector Assignment) vs. `val_df[y_val]` (`KeyError`):**
   * `y_val` and `y_val_pred` are **already** `116` float values, not column-name strings! Writing `val_df[y_val]` makes pandas look for `116` columns named `"34.4827..."`. Assign them directly on the right side of `=`.
2. **Two Separate `.sort_values()` Calls vs. `by=["col_A", "col_B"]`:**
   * Passing two columns to `.sort_values(by=["col_A", "col_B"])` sorts **100% by `col_A`** and only uses `col_B` to break **exact ties**. To compare **Predicted Top-3** against **Actual Top-3** within each year (`2022` separately, `2023` separately), sort twice!
3. **Top-Order Extremes vs. Population Average:**
   * By mathematical definition, every county outside `actual_top3` has a lower actual rate than `#1–#3`—that does **not** make them "healthy"! Comparing `pred_top3`'s `actual_stays_per_1000` against the **`~30.17` statewide average** showed `5/6` model picks were genuinely high-need, while surfacing an error-analysis mystery (`C35`, `~190` enrollees, hit `actual_top3` twice despite low predictions).

---

### Fuzzy Spot #10: Positive (`+`) vs. Negative (`-`) Weights (`model.coef_`) — Complete Mental Model

When you inspect `weights_df` in `main.ipynb` (Cell 25), our `LinearRegression` model predicts next year's hospital stays using this exact arithmetic recipe:

$$\hat{y} = \underbrace{30.17}_{\text{intercept } b} + w_1 z_1 + w_2 z_2 + \dots + w_{11} z_{11}$$

If positive vs. negative weights still feel backward or fuzzy, it is almost always because **three separate ideas** are getting tangled together. Let's untangle them one by one!

#### 1. Two Mental Traps to Break First

* **Trap A — The Everyday English Trap (`"Positive"` $\neq$ `"Good"`):**
  * In everyday conversation, *"positive"* sounds healthy/helpful and *"negative"* sounds harmful. (Medicine has the same trap: a *"positive flu test"* means you *have* the flu!)
  * In regression math, `+` and `-` have **zero moral meaning**—they are simply **elevator arrows on the target number $\hat{y}$** (**Next Year's Preventable Hospital Stays per 1,000 Enrollees**):
    * **Positive weight (`+`):** Turning this feature **UP** pushes predicted hospital stays **UP** ($\uparrow$ feature $\implies \uparrow \hat{y}$, **Tandem Pedals** moving together).
    * **Negative weight (`-`):** Turning this feature **UP** pushes predicted hospital stays **DOWN** ($\uparrow$ feature $\implies \downarrow \hat{y}$, **Playground Seesaw** moving in opposite directions).

* **Trap B — The Sorted-Table Illusion (`-4.10` at the Bottom Is NOT "Weak"!):**
  * When you sort `weights_df` with `.sort_values(by="Coefficients", ascending=False)`, `wellness_visit = -4.0996` lands at the **very bottom** of the table.
  * Don't let "bottom of the table" trick your brain into thinking *"smallest / least important"!*
  * **Zero (`0.00`) in the middle of the table means "no effect"** (like `other_stays_per_1000 = -0.0028`, a nearly disconnected dial).
  * Every weight $w_j$ actually gives you **two separate pieces of information**:
    1. **The Sign (`+` or `-`) = Direction:** Does raising this feature push predicted stays UP (`+`) or DOWN (`-`)?
    2. **The Absolute Value (`|w_j|`, ignoring the minus sign) = Strength:** How far from `0` is it? Because `|-4.10| = 4.10` vs. `|+1.76| = 1.76`, `wellness_visit` is **more than $2\times$ stronger** than any other feature in the model!

```text
STRONG DOWNWARD PULL               NO EFFECT               STRONG UPWARD PUSH
(Fewer Hospital Stays)            (Near Zero)             (More Hospital Stays)
<======================================|======================================>
-4.10                        -1.12    0.00   +0.39           +1.76
wellness_visit          urgentcare   other   prev_stays      er_visits
```

---

#### 2. Why TWO Signs Multiply Together ($w_j \times z_j$) — The 4-Case Cheat Sheet

Here is the #1 reason regression weights feel tricky: **there isn't just one sign—there are two!**
1. **Model Weight ($w_j$ from `model.coef_`):** Fixed rule learned from `train_df` (*is this feature a Tandem Pedal `+` or a Seesaw `-`?*).
2. **County Z-Score ($z_j$ from `StandardScaler`):** Specific to one county in one year (*is this county **above average** ($z_j > 0$), **right at average** ($z_j = 0$), or **below average** ($z_j < 0$) on feature $j$?*).

Watch how $w_j \times z_j$ works across all 4 combinations (holding the other 10 features at average, $z = 0$, so we start at `30.17`):

| Feature & Analogy | Model Weight ($w_j$) | County's Feature Level ($z_j$) | Multiplication ($w_j \times z_j$) | Predicted Stays ($\hat{y}$) | Plain-English Story |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`er_visits_per_1000`**<br>*(Tandem Pedal `+`)* | **`+1.76`** | **`+1.0`** *(High ER county: 1 SD above avg)* | `(+1.76) * (+1.0)` = **`+1.76`** | `30.17 + 1.76` = **`31.93`** | High ER usage this year $\rightarrow$ **MORE** hospital stays next year. |
| **`er_visits_per_1000`**<br>*(Tandem Pedal `+`)* | **`+1.76`** | **`-1.0`** *(Low ER county: 1 SD below avg)* | `(+1.76) * (-1.0)` = **`-1.76`** | `30.17 - 1.76` = **`28.41`** | Low ER usage this year $\rightarrow$ **FEWER** hospital stays next year. |
| **`wellness_visit`**<br>*(Seesaw `-`)* | **`-4.10`** | **`+1.0`** *(High checkup county: 1 SD above avg)* | `(-4.10) * (+1.0)` = **`-4.10`** | `30.17 - 4.10` = **`26.07`** | Routine checkup side goes UP $\rightarrow$ hospital stays side goes **DOWN**! |
| **`wellness_visit`**<br>*(Seesaw `-`)* | **`-4.10`** | **`-1.0`** *(Stigma / low checkup county: 1 SD below avg)* | `(-4.10) * (-1.0)` = **`+4.10`** | `30.17 + 4.10` = **`34.27`** | Routine checkup side drops DOWN (*minus $\times$ minus = plus!*) $\rightarrow$ hospital stays shoot **UP**! |

---

#### 3. Mini Walkthrough — Watching `model.predict()` Score One County End-to-End

Suppose **County X** is completely average (`z = 0`) on 9 of our 11 features (so $w_j \times 0 = 0$ for all 9), **1 SD above average** on ER visits ($z_{\text{ER}} = +1.0$), and **1 SD below average** on wellness checkups ($z_{\text{wellness}} = -1.0$). Here is literally all `model.predict()` does:

$$\hat{y} = \underbrace{30.17}_{\text{average county}} + \underbrace{(+1.76)(+1.0)}_{\text{high ER: } +1.76} + \underbrace{(-4.10)(-1.0)}_{\text{skipped checkups: } +4.10} + \underbrace{0}_{\text{other 9 features}} = \mathbf{36.03}\text{ stays per 1,000}$$

* **Important Interpretability Caveat (*Ceteris Paribus*):** Each linear regression weight $w_j$ measures the expected change in $\hat{y}$ for a `1-SD` increase in feature $j$ **while holding the other 10 features constant**. When two features overlap in real life, they **share/split the credit** across their weights!
* **Why We Save `(scaler, model, feature_cols)` Together Next:** Because `model.coef_` expects standardized z-scores ($z_j$), feeding raw unscaled `office_visits_per_1000` (`~1,100`) into `+0.71` without `scaler` would add `+781` stays and blow up inference! Using [`joblib.dump`](https://joblib.readthedocs.io/en/stable/generated/joblib.dump.html) locks `scaler`, `model`, and `feature_cols` together.

---

#### 4. Reference Copy of Your `weights_df` Output (`main.ipynb` Cell 25) & Active Check

| Feature | Standardized Weight (`model.coef_`) |
| :--- | :---: |
| `er_visits_per_1000` | `+1.7642` |
| `office_visits_per_1000` | `+0.7060` |
| `diabetes_on_record` | `+0.6773` |
| `hypertension_on_record` | `+0.4015` |
| `preventable_stays_per_1000` | `+0.3857` |
| `mean_age` | `+0.3215` |
| `female_share` | `+0.2708` |
| `other_stays_per_1000` | `-0.0028` |
| `died_this_year` | `-0.7339` |
| `urgentcare_visits_per_1000` | `-1.1171` |
| `wellness_visit` | `-4.0996` |

> [!NOTE]
> **Session 7 Coefficient Takeaways (Resolved):**
> 1. **Domain / Construct Alignment (`wellness_visit = -4.10`):** `wellness_visit` is an **input feature (`X`)** measuring Year-1 routine-care behavior (never a "label"—`target_stays_per_1000` is our target label `y`). While historical data cannot test whether outreach shifts stigma (Arrow A), `-4.10` confirms low checkup rates strongly predict higher next-year hospitalizations (Arrow B).
> 2. **Ascertainment Bias (`*_on_record`):** Diagnoses require a prior doctor visit, so care-avoidant communities under-record chronic disease until an acute crisis, dampening `diabetes_on_record` (`+0.68`) and `hypertension_on_record` (`+0.40`).
> 3. **Multicollinearity & Leading-Indicator Signal (`er_visits_per_1000 = +1.76` vs. `preventable_stays_per_1000 = +0.39`):** Emergency-admitted preventable stays are nested inside `er_visits`; correlated features split credit in OLS, and higher-volume ER trips (`~400/1,000` vs. `~30/1,000`) capture same-day "near-misses" with far less small-county noise.

---

## Part 4: Phase 2b–2c Complete Modeling, Evaluation & Production Pipeline Reference

### 1. Experiment Scoreboard (`experiments_df`) — Why `RidgeCV` Won

| Model / Run | Features | Key Settings | Train MAE | Val MAE (Optimizing) | Val RMSE (Diagnostic) | `2022` Top-3 | `2023` Top-3 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`2. Ridge Regression (L2)`** *(Champion)* | `11` standardized | `alpha=100.0 (RidgeCV)` | `6.4810` | **`7.1150`** | `9.3251` | `0/3` | `1/3` |
| `1. Linear Regression (OLS)` | `11` standardized | `fit_intercept=True` | `6.3993` | `7.1414` | `9.2268` | `0/3` | `1/3` |
| `3. Random Forest` | `11` standardized | `200` trees, `max_depth=4`, `min_leaf=5` | `5.6095` | `7.5631` | `9.7485` | `0/3` | `1/3` |
| `0a. Dummy Mean (No ML)` | None (train mean) | `strategy='mean'` | `7.5380` | `7.5645` | `9.6488` | `N/A` | `N/A` |
| `0b. Persistence (No ML)` | `1` (current-year stays) | `next_year = this_year` | `9.2426` | `8.5267` | `11.9773` | `0/3` | `1/3` |

* **Three Interview-Ready Takeaways from This Table:**
  1. **Why `Persistence` (`8.53`) lost even to `Dummy Mean` (`7.56`):** Copying a noisy small county's one-year spike into next year suffers severe **Regression to the Mean** (`Val RMSE = 11.98`).
  2. **Why `RandomForest` (`Train = 5.61`, `Val = 7.56`) trailed linear models:** On small, noisy tabular panels (`464` training rows) where the underlying signal is largely monotonic/additive, even shallow trees memorize idiosyncratic county fluctuations (**variance / mild overfitting**).
  3. **Why `RidgeCV` (`alpha = 100.0`, `Val MAE = 7.1150`) edged out OLS (`7.1414`):** `L2` regularization shrinks overlapping utilization weights (`er_visits_per_1000`, `office_visits_per_1000`, `preventable_stays_per_1000`), slightly raising `Train MAE` (`6.40` $\rightarrow$ `6.48`) to lower out-of-sample `Val MAE` (**Bias-Variance Tradeoff**).

---

### 2. Final `2024` Holdout Test, Equity Audit & MAUP Sensitivity (`Phase 2c`)
* **Blind `2024` Holdout Test (`RidgeCV` predicting `2025` stays):**
  * **`Test MAE = 7.01`** (`7.0082` — generalizing cleanly in line with `Val MAE = 7.12`), **`Test RMSE = 9.21`**, and **`1/3` exact Top-3 overlap** (`C21` at `54.42` actual stays/1,000).
  * **Decision Utility Check:** All 3 predicted Top-3 counties (`C58`: `35.77`, `C08`: `39.69`, `C21`: `54.42`) exceeded the statewide `2025` mean (`30.96`), averaging **`43.30` actual preventable stays per 1,000** (`+40%` above average county need).
* **Subgroup & Care-Access Equity Audit (`2022–2024` out-of-sample):**
  * Checked `Actual - Predicted` signed gaps across Older (`>= median age`, `-0.53`), Younger (`-3.57`), Higher/Lower Female Share (`-2.17` / `-1.93`), and Care-Avoidant (`<25th pct` checkups, `-3.28`, predicting `35.35` vs. `32.07` actual). None of these slices suffered systematic under-prediction.
* **MAUP (`community_id`) Sensitivity Check (`2025`, `>=100` enrollees):**
  * Flagged high-need local communities running `+27` to `+34` stays/1,000 above their parent county averages—including `C55-01` (`84.75` vs. `51.02`), `C51-02` (`77.67` vs. `46.14`, with only `24%` checkups), `C21-03` (`85.94`), `C49-01` (`70.80` inside `6,050`-enrollee `C49`), and `C27-01` (`68.70`)—demonstrating how neighborhood spot-checks counter **Aggregation Masking**.

---

### 3. Production Model Persistence (`model/`) & `2026` Outreach Cohort
* **Why `sklearn.pipeline.Pipeline` Beats Saving Loose Objects:**
  * `final_pipeline = Pipeline([("scaler", StandardScaler()), ("regressor", clone(best_estimator))])` fit on all `638` labeled county-years (`2014–2024`) and saved to **`model/outreach_model.joblib`** (with **`model/model_metadata.json`**) guarantees raw feature DataFrames (`inference_2025_df[loaded_model.feature_names_in_]`) are standardized and scored in a single `.predict()` call—eliminating **training-serving skew**.
* **Final `2026` California Outreach Recommendations (Scored on `2025` Data):**
  * **Active `2026` Campaign Cohort (Top 3):** **`#1 C17`** (`40.38` predicted stays/1,000), **`#2 C21`** (`40.37`), **`#3 C08`** (`38.05`).
  * **Matched High-Need Comparison Cohort (`#4–#6`):** **`#4 C15`** (`37.34`), **`#5 C51`** (`36.90`), **`#6 C58`** (`36.78`) — used to evaluate the Phase 1a Year-1 target (`>=10%` relative checkup lift) and test our **explicit untested causal assumption** that outreach shifts community doctor stigma.

---

## Part 5: Official Documentation & Focused Reading List

All technical statements above carry **High confidence** and can be verified directly in these official docs:

1. **[scikit-learn: `StandardScaler` API & User Guide](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)** — `mean_`, `scale_`, `.fit_transform()` vs. `.transform()`.
2. **[scikit-learn: Common Pitfalls & Data Leakage in Preprocessing](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)** — Preventing preprocessing leakage with `Pipeline`.
3. **[scikit-learn: Ordinary Least Squares & Ridge Regression (`RidgeCV`)](https://scikit-learn.org/stable/modules/linear_model.html#ridge-regression-and-classification)** — How `L2` shrinkage stabilizes correlated predictors.
4. **[scikit-learn: `RandomForestRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)** — Controlling tree variance with `max_depth` and `min_samples_leaf`.
5. **[scikit-learn: Regression Metrics (`mean_absolute_error` & `root_mean_squared_error`)](https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics)** — $L_1$ vs. $L_2$ evaluation loss.
6. **[scikit-learn: `Pipeline` & Model Persistence with `joblib`](https://scikit-learn.org/stable/model_persistence.html)** — Bundling preprocessing + estimator artifacts safely on disk.
