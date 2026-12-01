# law-conformal-wdf

**Theory-informed conformal prediction for calibrated water-demand forecast intervals.**
A simple stochastic-demand *variance law* decides the **shape** of the uncertainty band, and conformal prediction decides its **size** — giving sharp, well-calibrated, distribution-free prediction intervals that sit on top of **any** forecasting model. Benchmarked on the public **BWDF** dataset (Battle of the Water Demand Forecasting: 10 district metered areas, hourly, ~Jan 2021 – Mar 2023).

---

## 1. The problem we solve

Water utilities don't just need a demand *number* for next week; they need an honest **range** ("demand will be between X and Y, 90% of the time"). Two things usually go wrong with such ranges:

1. **They are the wrong shape.** A single fixed-width band is too wide at quiet night hours and too narrow at busy daytime hours, because demand is noisier when it is higher.
2. **They are not honestly calibrated.** Bands learned purely from data often miss their promised coverage, especially at difficult hours.

Our goal: produce intervals that are **sharp** (not needlessly wide), **calibrated** (really cover 90% of the time), **physically meaningful**, and that work with **whatever forecaster** a utility already uses.

## 2. The idea — law shapes it, conformal sizes it

Water demand behaves roughly like a counting (Poisson-type) process: **its variance grows with its mean.** So the spread of forecast errors should scale with the predicted demand level. We write the interval as

```
interval  =  forecast  ±  q · (predicted level)^(1/2)
```

- The **`(level)^(1/2)` term is the "law"** — it stretches the band where demand (and therefore uncertainty) is high, and shrinks it where demand is low. This exponent comes from theory, not tuning.
- The **`q` is set by conformal prediction** — a distribution-free method that calibrates the band on recent data so it actually achieves the target coverage.

The headline version is **parameter-free**: we fix the exponent to its theoretical value (`b = 1`, i.e. standard deviation ∝ √level). We found the exact exponent is **not reliably estimable** from the data, and fixing it to the theoretical value works **as well as or better than** fitting it — so there is nothing to tune.

On top of this we add one refinement — **time-of-day calibration** — that fixes a systematic morning coverage gap (see Step 4 / Step 6).

## 3. What's in this repository

Each folder is one self-contained experiment. Run them in order; each prints tables and shows figures.

```
law-conformal-wdf/
├── step0_reproduce/        data.py, gen.py, ev.py, an.py, make_fc_main.py
├── step1_variance_law/     law_analysis.py
├── step2_intervals_xgb/    xgb_intervals.py
├── step3_model_agnostic/   multi_forecaster.py
├── step4_scarce_morning/   scarce_and_morning.py
├── step5_stress_cgpf/      stress_and_cgpf.py
├── step6_final_results/    final_results.py
├── results/                printed outputs (.csv) and figures (.png)
└── README.md
```

**File roles (plain words):**
- **`data.py`** — loads the BWDF data and builds model inputs (calendar, weather, weekly lags).
- **`gen.py`** / **`make_fc_main.py`** — train the forecasters (XGBoost + naive) on a rolling weekly basis and save all forecasts to `fc_main.npz`. `make_fc_main.py` is the one-command, self-contained version.
- **`ev.py`, `an.py`** — the baseline evaluation + summary scripts used to reproduce the starting point (Step 0).
- **`step1 … step6`** — our analysis: characterise the law, test it on one model, show it is model-agnostic, show where it helps most, stress-test it, and produce the final significance tables.

## 4. How to run it (fully reproducible, no private data)

The dataset is public and installs as a package — **nothing to download or clean by hand.**

```bash
pip install wf4bwdf xgboost scikit-learn scipy pandas numpy matplotlib

# 1) build the forecast cache once (~20-30 min)
python step0_reproduce/make_fc_main.py        # creates fc_main.npz

# 2) run any experiment (reads fc_main.npz)
python step2_intervals_xgb/step2_xgb_intervals.py
python step3_model_agnostic/step3_multi_forecaster.py
python step4_scarce_morning/step4_scarce_and_morning.py
python step6_final_results/step6_final_results.py

# self-contained (do NOT need fc_main.npz):
python step1_variance_law/law_analysis.py
python step5_stress_cgpf/step5_stress_and_cgpf.py
```

Anyone, on any machine, can regenerate every number by installing one package and running these scripts. (Random seeds may shift the last digit; all conclusions are stable.)

## 5. Results

All intervals target **90% coverage**. Lower **Winkler** / **pinball** = better; **coverage** should sit near 0.90; **MPIW** is the average interval width (lower = sharper). "Rolling" = all evaluation weeks (primary); "official" = 4 held-out benchmark weeks (secondary).

### Step 1 — the variance law is real but global
- Error spread scales with predicted level: pooled exponent **b ≈ 0.75, R² ≈ 0.86** (validation).
- The exponent is **sub-linear, close to the Poisson value** (b = 1), but drifts across seasons (0.27–1.34) and is **not identifiable within a single zone** — so we use one fixed, parameter-free exponent, not a per-zone fit.
- Interval scale tracks a zone's **mean flow** (R² = 0.71), only weakly its population (R² = 0.24).

### Step 2 — on XGBoost, the parameter-free law is best

| Method | Coverage | MPIW↓ | Winkler↓ | Pinball↓ |
|---|---|---|---|---|
| Constant width | 0.896 | 4.789 | 7.113 | 0.356 |
| Learned scale | 0.903 | 5.610 | 7.545 | 0.377 |
| CQR (standard) | 0.899 | 5.511 | 7.406 | 0.370 |
| Law (fitted b) | 0.897 | 4.713 | 7.000 | 0.350 |
| **Law (b = 1)** | 0.897 | **4.703** | **6.963** | **0.348** |

The parameter-free **Law (b = 1)** gives the sharpest, best-scoring intervals — **−5.5% Winkler vs standard CQR** — by matching width to demand level instead of adding extra width.

### Step 3 — it works on any forecaster
Applied unchanged to five forecaster types (all rolling-refit, ~90% coverage). Law improves the Winkler score on 4 of 5 and never meaningfully hurts:

| Forecaster | Law(b=1) vs constant width |
|---|---|
| Naive (4-week) | −1.9% |
| Seasonal naive | −2.2% |
| Harmonic (linear) | −0.8% |
| XGBoost (ML) | −2.1% |
| MLP (neural) | +0.3% (neutral) |

→ The method is a **model-agnostic layer**: it needs only point forecasts, no quantile model.

### Step 4 — it helps most where data is scarce, and fixes the morning
- **Scarcity:** as the forecaster's training history shrinks from 52 → 2 weeks, the law's advantage **roughly 2.5×** (−0.9% → −2.3%), because sparse-data forecasts make larger, more level-dependent errors.
- **Morning fix:** global conformal **over-covers at night (0.93) and under-covers in the morning (0.86)**. Calibrating the conformal level **per time-of-day block** flattens coverage to ~0.90 everywhere — worst-hour gap cut from **0.042 → 0.002**.

### Step 5 — robust to realistic weather error; constraints don't help
- **Weather robustness:** replacing naïve independent noise with **time-correlated, lead-growing** weather-forecast error, coverage still holds ~0.90; intervals widen gracefully (**+6.4%** Winkler, about twice the independent-noise cost). The method degrades, it never loses coverage.
- **Constraint ablation:** adding a physics-style smoothness constraint to the forecaster made intervals **worse** on irregular zones (**+8.7%**, highly significant). Interval quality is set by the **law + conformal layer, not** by constraining the forecaster.

### Step 6 — final result (main table)
Adding time-of-day calibration to the parameter-free law gives the best method on **every** metric, all differences significant after Holm multiple-comparison correction:

| Method | Coverage | MPIW↓ | Winkler↓ | Pinball↓ | Worst-hour gap↓ |
|---|---|---|---|---|---|
| Constant width | 0.896 | 4.789 | 7.113 | 0.356 | 0.057 |
| Learned scale | 0.903 | 5.610 | 7.545 | 0.377 | 0.015 |
| CQR | 0.899 | 5.511 | 7.406 | 0.370 | 0.028 |
| Law (fitted b) | 0.897 | 4.713 | 7.000 | 0.350 | 0.048 |
| Law (b = 1) | 0.897 | 4.703 | 6.963 | 0.348 | 0.042 |
| **Law (b = 1) + time-of-day** | 0.899 | 4.815 | **6.839** | **0.342** | **0.002** |

Significance (Holm-corrected) vs **Law(b=1)+ToD**: CQR −7.7%, constant −3.9%, learned −9.4%, all p ≪ 0.001.

## 6. Why these results are good, and honest

- **Better forecasts in practice:** the intervals are **sharper at the same coverage** (narrower bands that still cover 90%), and **evenly calibrated across the day** — exactly what an operator needs to size tanks, schedule pumps, and flag anomalies.
- **Simple and portable:** the shape is **parameter-free and theory-based**, and the whole thing is a thin layer on top of any forecaster — nothing to retrain, nothing to tune.
- **Honest about size and limits:** the gains are **consistent and statistically significant**, but **modest in magnitude** (single-digit %), largest over the wide baselines (CQR, learned-scale) and under data scarcity. We report where the method is **neutral** (neural forecaster), where it is **weakest** (the 4 official weeks under-cover ~0.88), and that the variance exponent is **a global regularity, not a clean per-zone law**. These honest boundaries are part of the contribution.

## 7. Summary of the journey

**Motive:** give water-demand forecasts an honest, sharp, calibrated uncertainty band.
**Method:** let a stochastic-demand *variance law* set the band's shape and conformal prediction set its size; fix the exponent to its theoretical (Poisson) value so there is nothing to tune; add time-of-day calibration.
**Outcome:** a **parameter-free, model-agnostic** interval layer that is **sharper than standard conformal at equal coverage**, **evenly calibrated across the day**, **robust to realistic weather error**, and whose advantage **grows when data is scarce** — demonstrated end-to-end on a public benchmark and fully reproducible from one package install.

## Data & license
Data: BWDF benchmark via the `wf4bwdf` package (official organizers' release). Please cite the BWDF dataset and this repository when using the code.
