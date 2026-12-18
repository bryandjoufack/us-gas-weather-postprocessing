# Probabilistic Weather Post-Processing & US Natural Gas Storage Modeling — v2

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-4.x-brightgreen)
![SciPy](https://img.shields.io/badge/SciPy-Optimization%20%26%20Stats-orange)
![Statsmodels](https://img.shields.io/badge/Statsmodels-Econometrics-blueviolet)
![Status](https://img.shields.io/badge/Validation-Strict%20Walk--Forward%20OOS-success)
![Robustness](https://img.shields.io/badge/Robustness-Bootstrap%20%2B%20Diebold--Mariano-informational)

An end-to-end, leak-free quantitative research pipeline. It post-processes **NOAA GEFS** ensemble temperature forecasts against **ERA5** reanalysis (**2021–2025**) to produce CRPS-calibrated **Population-Weighted Degree Day (`PWHDD` / `PWCDD`)** distributions. It then audits tail risk and synthetic weather-derivative pricing (**Linear Swaps, Vanilla Bachelier Calls & Digital Calls**), translates 7-day weather forecasts into **EIA Lower 48 weekly working gas storage** changes (in **Bcf**), and, new in v2, **stress-tests every Test 2025 conclusion** with significance tests, simple benchmarks and ensemble-based scoring.

> **What is v2?** `weather_to_gas_pipeline_v2.ipynb` is a corrected copy of the original notebook, which is kept unchanged for reference. It fixes 7 methodological issues (FIX-0 to FIX-6) and adds a **Phase 5 robustness audit** of the Test 2025 results. All numbers in this README come from the executed v2 notebook. The original README is kept as [`README.md`](README.md), and the full technical report is in [`report/report.pdf`](report/report.pdf).

---

## Table of Contents

0. [What Changed in v2](#0-what-changed-in-v2)
1. [Motivation & Desk Context](#1-motivation--desk-context)
2. [Data Sources & Anti-Leakage Design](#2-data-sources--anti-leakage-design)
3. [Pipeline Architecture & Methodology](#3-pipeline-architecture--methodology)
4. [Empirical Results (Out-of-Sample Test 2025)](#4-empirical-results-out-of-sample-test-2025)
   - [4.0 Probabilistic Skill of the Daily Indices](#40-probabilistic-skill-of-the-daily-indices)
   - [4.1 Extreme Weather Derivative Pricing (Bachelier)](#41-extreme-weather-derivative-pricing-bachelier)
   - [4.2 Tail Risk Audit (95% VaR & Expected Shortfall)](#42-tail-risk-audit-95-var--expected-shortfall)
   - [4.3 Economic Value Benchmark & SNR Position Sizing](#43-economic-value-benchmark--snr-position-sizing)
   - [4.4 Fundamental EIA Storage Model & Bcf Attribution](#44-fundamental-eia-storage-model--bcf-attribution)
5. [Phase 5 — Robustness Audit of Test 2025 (New in v2)](#5-phase-5--robustness-audit-of-test-2025-new-in-v2)
6. [Operational Synthesis](#6-operational-synthesis)
7. [Methodological Limitations & Extensions](#7-methodological-limitations--extensions)
8. [Repository Structure & Quickstart](#8-repository-structure--quickstart)

---

## 0. What Changed in v2

### 0.1 Corrections

| Fix | Issue in v1 | Correction in v2 |
| :--- | :--- | :--- |
| **FIX-0** — Separate outputs | Re-running the notebook overwrote the v1 tables and figures | Raw downloads stay cached in `data/raw` (shared); v2 writes to `data/processed_v2` and `figures_v2` |
| **FIX-1** — 00Z only | The archive only holds 00Z runs, but the code and docs still mentioned 12Z | An assertion checks that every GEFS initialisation is a 00Z run |
| **FIX-2** — Real-time bias memory | The rolling residual features at init $t$ used residuals up to target day $t-1$, which needs ERA5 one day after the fact (ERA5 is published with a lag of about 5 days) | The 14-day and 30-day windows now end on target day $t-6$ (`ROLL_LAG_DAYS = 6`, min. 5 and 10 observations) |
| **FIX-3** — Embargo | A 31-day CV embargo covered the 30-day memory but not the new lag | Embargo raised to **36 days** (30-day memory + 6-day lag); purge stays at 7 days |
| **FIX-4** — Dead code | A legacy rename guard for a misspelt column was never triggered | Removed |
| **FIX-5** — EIA lags | `shift(2)` on the storage level assumed consecutive EIA weeks without checking | An assertion checks that EIA weeks are consecutive before `storage_lag2` is built |
| **FIX-6** — Storage model selection | `M2_Pruned` was chosen with knowledge of the 2025 test results | The specification is now selected on **Validation 2024** (models fitted on 2021–2023), so 2025 stays untouched |

A regression test confirms that switching the lag back to 1 reproduces the v1 features exactly (max. absolute difference 0 on 89,278 rows) and the v1 walk-forward scores.

### 0.2 Additions — Phase 5 robustness audit

- Extended calibration diagnostics: coverage of the 50/80/90% intervals, PIT moments and tails, KS test, log score, Winkler interval score, Brier decomposition and reliability diagrams.
- **Statistical significance**: moving-block bootstrap (7-day blocks, 2,000 resamples) and **Diebold–Mariano** tests (Newey–West lag 7, HLN correction).
- **Simple benchmarks**: climatology, debiased GEFS, and debiased + spread-inflated GEFS.
- **Ensemble-based scoring**: fair ensemble CRPS (Ferro 2014) and rank histograms.
- **Look-ahead sensitivity**: lag 1 vs lag 6 vs no rolling memory, retrained end to end.
- **EIA storage**: five-year-average benchmark, member-based weekly uncertainty, Jensen term and Bcf prediction intervals.
- **Economic value**: HAC (Newey–West) $t$-statistics and transaction-cost grids.

### 0.3 Impact on the headline numbers (Test 2025, walk-forward models)

| Metric | v1 | v2 | Comment |
| :--- | :---: | :---: | :--- |
| Winter `PWHDD` CRPSS vs raw — `EMOS_WF_21_24` | 14.3% | 14.3% | EMOS has no rolling features, so it is unchanged |
| Winter `PWHDD` CRPSS vs raw — `LGBM_Seas_21_24` | 12.3% | **13.4%** | Slightly better with the realistic lag |
| Summer `PWCDD` CRPSS vs raw — `LGBM_Seas_21_24` | 42.4% | **43.3%** | Slightly better with the realistic lag |
| Winter 95% VaR breach — `LGBM_Seas_21_24` (target 5%) | 5.93% | **5.15%** | Closer to the target |
| Winter `P90` digital BSS vs raw — best model | 17.8% (`EMOS_WF`) | **18.3%** (`LGBM_Ann`) | EMOS still 17.8% |
| Storage model selection | Chosen on 2025 | **Chosen on 2024** | `M2_Pruned` is still retained |

The look-ahead concern did **not** inflate the v1 results; the conclusions survive the corrections (see [§5.5](#55-sensitivity-to-the-lag-of-the-bias-memory)).

---

## 1. Motivation & Desk Context

Weather is the dominant short-term demand driver in the US natural gas market. It governs residential and commercial heating load (`PWHDD`) in winter and gas-fired power burn (`PWCDD`) in summer. Raw Numerical Weather Prediction (NWP) ensembles such as **NOAA GEFS**, however, suffer from two well-documented flaws:

* **Systematic Seasonal Bias:** Raw GEFS has a persistent warm bias. It under-forecasts winter `PWHDD` and over-forecasts summer `PWCDD`. Random daily noise partly cancels over a week, but systematic bias compounds linearly ($\times 7$) across a weekly EIA storage window.
* **Severe Under-Dispersion:** The raw ensemble spread underestimates the true forecast uncertainty, especially at short horizons (`D+1`, `D+2`) and in extreme regimes. This causes high 95% VaR breach rates and mispriced out-of-the-money weather options.

This project builds a complete quantitative bridge from raw NWP ensemble outputs to calibrated predictive distributions, risk-managed derivative valuation, and physical natural gas storage forecasts in **Bcf**.

---

## 2. Data Sources & Anti-Leakage Design

| Dataset | Role | Granularity & Horizon | Period |
| :--- | :--- | :--- | :--- |
| **NOAA GEFS (00Z runs, 31 members)** | Raw NWP ensemble forecasts (mean, spread, members) | Daily, `lead_days = 1..7` | 2021–2025 |
| **ERA5 Reanalysis (Open-Meteo)** | Ground-truth realised temperatures (`PWHDD`, `PWCDD`, base 65°F) | 7 demand hubs, population-weighted national index | 2021–2025 |
| **EIA Weekly Natural Gas Storage** | Physical Lower 48 working gas stocks (`ngshistory.xls`, as of 10 Dec 2026) | Weekly (Sat–Fri EIA week, in Bcf) | 2021–2025 |

Demand hubs and population weights: New York 0.28, Chicago 0.15, Houston 0.12, Philadelphia 0.12, Atlanta 0.11, Boston 0.11, Detroit 0.11.

### Strict Walk-Forward & Causality Guardrails

* **Temporal Split:** **Train 2021–2023**, **Validation 2024**, **Test 2025**. Winter = Nov–Mar, summer = May–Sep. Models are evaluated in two regimes on 2025: *frozen* (fitted on 2021–2023 and selected on 2024) and *walk-forward* (`*_21_24`, refitted on 2021–2024). Option strikes (`P75`/`P85`/`P90`) and storage OLS coefficients are fitted on 2021–2024 only.
* **Purged & Embargoed CV:** LightGBM uses blocked cross-validation on initialisation dates with a **7-day purge** and a **36-day embargo** (v2), so the 30-day memory cannot carry validation information into training rows.
* **Real-Time Bias Memory (v2):** The rolling residual features only use residuals that are available at forecast time, i.e. ending **6 days** before the initialisation (ERA5 latency).
* **Stress-Test Regime (2025):** 2025 had unusually frequent extremes. The 2021–2024 `P90` thresholds were exceeded on **18.8%** of winter days (`PWHDD > 34.48`) and **20.3%** of summer days (`PWCDD > 13.81`), nearly **2x** the climatological 10%.
* **Non-Overlapping Economic Evaluation:** Daily PnL streams are aggregated by settled `target_date` (one observation per calendar day) to avoid horizon-overlap Sharpe inflation. In v2, significance is also computed with HAC standard errors.
* **Exact EIA Calendar Alignment (Zero Look-Ahead):** Each EIA week ending Friday $W$ spans Saturday $W-6$ to Friday $W$. The Friday $W-7$ (`00Z`) GEFS run covers `lead_days = 1..7`, i.e. 100% of the physical EIA week, **7 days before week-end** and **13 days before Thursday's 10:30 AM ET EIA release**. Storage-level conditioning therefore uses **`storage_lag2`** (`shift(2)`), the most recent report published by Thursday $W-8$. In v2, an assertion checks that the weeks are consecutive.

---

## 3. Pipeline Architecture & Methodology

```text
NOAA GEFS (00Z runs, 31 members, D+1..D+7) + ERA5 Reanalysis (2021–2025)
        │
        ▼
[Phase 1–2] Probabilistic Post-Processing (Train 2021–23, Val 2024, Test 2025; walk-forward refit 2021–24)
    ├── GEFS_Raw        : Raw ensemble mean & spread (uncalibrated benchmark)
    ├── EMOS_WF_21_24   : CRPS-minimised Ensemble Model Output Statistics (L-BFGS-B)
    ├── EMOS+           : EMOS + rolling bias memory (ablation, Validation 2024)
    ├── LGBM_Ann_21_24  : LightGBM mean debiasing + annual variance calibration
    └── LGBM_Seas_21_24 : LightGBM mean debiasing + seasonal variance calibration
        │
        ├──▶ [Phase 3] Weather Derivatives Valuation & Tail Risk Audit
        │        • Digital & Vanilla Bachelier Calls at historical P75 / P85 / P90 strikes
        │        • 95% VaR, Expected Shortfall, Pinball Loss & Top-5% extreme shock audit
        │        • Economic Value Backtest vs GEFS_Raw (Swaps, Vanilla & Digital P85 Calls; Fixed vs SNR)
        │
        ├──▶ [Phase 4] Fundamental Bridge to EIA Lower 48 Weekly Storage (Bcf)
        │        • Weekly aggregation (Friday W-7 run → 206 Train wks / 51 OOS Test wks)
        │        • Model selection on Validation 2024 (v2) + A/B test on 2025
        │        • M2_Pruned OLS (+hdd_sq convexity) & Pure Weather Bcf Attribution
        │        • Causal 8-week Rolling Background Balance (lag-2) structural drift diagnostic
        │
        └──▶ [Phase 5, new in v2] Robustness Audit of Test 2025
                 • Calibration: coverage 50/80/90, PIT moments, KS, LogS, IS80, Brier decomposition
                 • Significance: moving-block bootstrap CIs + Diebold–Mariano (Newey–West, HLN)
                 • Benchmarks: climatology, debiased GEFS, debiased + inflated GEFS
                 • Ensemble scoring: fair CRPS, rank histograms
                 • Look-ahead sensitivity: lag 1 vs lag 6 vs no memory
                 • EIA: five-year average, member-based weekly uncertainty, Bcf intervals
                 • Economic value: HAC t-statistics + transaction costs
```

### Core Mathematical Formulations

#### 1. Probabilistic Post-Processing (Phase 2)

Predictive distributions are modelled as $`\mathcal{N}(\hat{\mu}_{t,h}, \hat{\sigma}_{t,h}^2)`$ for each lead $`h \in \{1,\dots,7\}`$, first per city and then rebuilt nationally from the 31 rescaled members.

* **`EMOS_WF_21_24`** fits a ridge mean per city and a variance $`\sigma^2 = a + b\,s^2`$ per city and lead by direct **CRPS minimisation** (`SciPy`, `L-BFGS-B`).
* **`LGBM_Ann_21_24` / `LGBM_Seas_21_24`** learn non-linear mean corrections with LightGBM. The predictive variance is calibrated either annually (`Ann`) or with a smooth seasonal multiplier $`\exp(c_1 \cos\omega d + c_2 \sin\omega d)`$ (`Seas`).
* **Rolling bias memory (v2).** For city $c$ and initialisation $t$, with $r_{c,s|s-1}$ the D+1 residual for target day $s$:

```math
\mathrm{roll}_L(c,t) = \frac{1}{L}\sum_{k=6}^{L+5} r_{c,\,t-k \mid t-k-1}, \qquad L \in \{14, 30\}
```

  In v1 the sum started at $k=1$, which needed ERA5 for day $t-1$ at forecast time.

#### 2. Bachelier Vanilla & Digital Call Valuation (Phase 3)

Under $\mathcal{N}(\hat{\mu}, \hat{\sigma}^2)$, the fair values of a Vanilla degree-day Call $C$ and a Digital Call $D$ (paying `$1` if $Y > K$) at strike $K$ are:

```math
C(\hat{\mu}, \hat{\sigma}; K) = (\hat{\mu} - K)\,\Phi(d) + \hat{\sigma}\,\phi(d), \qquad D(\hat{\mu}, \hat{\sigma}; K) = \Phi(d), \qquad d = \frac{\hat{\mu} - K}{\hat{\sigma}}
```

where $\Phi(\cdot)$ and $\phi(\cdot)$ are the standard normal CDF and PDF, and $\Delta = \Phi(d) = p$ is the digital exceedance probability.

#### 3. Signal-to-Noise Ratio (SNR) Position Sizing (Phase 3)

To isolate the risk-management value of a calibrated $\hat{\sigma}$ relative to naive fixed sizing ($w = \pm 1$), positions scale linearly with risk-adjusted conviction:

```math
w = \mathrm{clip}\left(\frac{\mathrm{FV}_{\mathrm{model}} - \mathrm{Price}_{\mathrm{market}}}{\sigma_{\mathrm{scale}}},\; -2.5,\; 2.5\right)
```

where $\sigma_{\mathrm{scale}}$ matches each payoff's local volatility:
* **Linear Swap:** $\sigma_{\mathrm{scale}} = \hat{\sigma}$
* **Vanilla `P85` Call:** $\sigma_{\mathrm{scale}} = \max(\Delta \cdot \hat{\sigma},\; 0.15)$
* **Digital `P85` Call:** $\sigma_{\mathrm{scale}} = \max(\sqrt{p(1 - p)},\; 0.05)$ *(exact Bernoulli payoff standard deviation, floored to prevent tail blow-up)*

#### 4. Physical EIA Weekly Storage Model — `M2_Pruned` (Phase 4)

Selected on Validation 2024 (v2) among linear, seasonal-interaction, quadratic and ridge specifications, then refitted on 2021–2024:

```math
\Delta \mathrm{Stock}_w = \beta_0 + \beta_{\mathrm{HDD}}\,\mathrm{PWHDD}_w + \beta_{\mathrm{CDD}}\,\mathrm{PWCDD}_w + \gamma_{\mathrm{HDD}}\,\frac{\mathrm{PWHDD}_w^2}{100} + \sum_{k=1}^{2}\left(a_k \sin \omega_k t + b_k \cos \omega_k t\right) + \beta_{\mathrm{lvl}}\,\mathrm{Stock}_{w-2}^{\mathrm{Tcf}} + \varepsilon_w
```

#### 5. Robustness Statistics (Phase 5, new in v2)

For two models $A$ and $B$ with daily losses $L_{A,t}$, $L_{B,t}$ (CRPS averaged over the 7 leads of each target day), the skill of $A$ over $B$ and the Diebold–Mariano statistic are:

```math
\mathrm{Skill}_{A|B} = 1 - \frac{\bar L_A}{\bar L_B}, \qquad \mathrm{DM} = \frac{\bar d}{\sqrt{\widehat{\mathrm{LRV}}_{\mathrm{NW}}(d)/n}}, \qquad d_t = L_{A,t} - L_{B,t}
```

with a Newey–West long-run variance (Bartlett kernel, lag 7), the Harvey–Leybourne–Newbold correction, and 95% intervals from a circular moving-block bootstrap (7-day blocks, 2,000 resamples, seed 42). The fair ensemble CRPS of an $m$-member ensemble is:

```math
\mathrm{CRPS}_{\mathrm{fair}} = \frac{1}{m}\sum_{i=1}^{m}\lvert x_i-y\rvert - \frac{1}{2m(m-1)}\sum_{i=1}^{m}\sum_{j=1}^{m}\lvert x_i-x_j\rvert
```

---

## 4. Empirical Results (Out-of-Sample Test 2025)

### 4.0 Probabilistic Skill of the Daily Indices

CRPS skill against raw GEFS (%), Test 2025. Frozen: fitted on 2021–2023. WF: walk-forward refit on 2021–2024.

| Season (2025) | Raw CRPS | `EMOS` frozen | `EMOS_WF_21_24` | `LGBM_Ann` frozen | `LGBM_Ann_21_24` | `LGBM_Seas` frozen | `LGBM_Seas_21_24` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Winter `PWHDD`** | 1.468 | 14.2% | **14.3%** | 13.4% | 13.2% | 13.7% | 13.4% |
| **Summer `PWCDD`** | 1.373 | 38.2% | 39.8% | 42.6% | 43.2% | 42.7% | **43.3%** |

* **Winter:** EMOS has the best CRPS, but its lead over `LGBM_Seas_21_24` (1.1% of CRPS) is **not significant** (95% CI [−3.5%, +1.0%], DM $p = 0.35$).
* **Summer:** `LGBM_Seas_21_24` beats EMOS by **5.8%** of CRPS (95% CI [0.9%, 10.3%], DM $p = 0.046$). The edge is concentrated at `D+1`–`D+2` (+19.4% and +12.4%) and vanishes by `D+7` (+0.3%).
* **Validation 2024 ablation:** adding the rolling bias memory to a linear EMOS mean (**EMOS+**) matches LightGBM in winter (25.1% vs 25.0%) and recovers most of its summer edge (53.1% vs 53.5%). LightGBM's advantage comes mainly from the adaptive bias memory, not from non-linear interactions.

---

### 4.1 Extreme Weather Derivative Pricing (Bachelier)

Raw GEFS strongly underprices winter cold calls (**−23.6%** at `P90`) and overprices summer heat calls (**+86.7%** at `P90`). Post-processing cuts the pricing bias by **2x–5x** at `P85`–`P90`, and almost removes it at the winter `P75`:

| Season & Historical Strike (2021–2024) | `GEFS_Raw` Rel. Bias | `EMOS_WF` Rel. Bias | `LGBM_Ann` Rel. Bias | `LGBM_Seas` Rel. Bias | Best Digital BSS% vs Raw |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Winter `P75` (28.91 HDD)** | −12.6% | −2.8% | −1.1% | **−0.1%** | — *(all ≤ 0%)* |
| **Winter `P85` (32.01 HDD)** | −17.4% | −6.8% | −5.1% | **−3.5%** | +4.2% (`LGBM_Ann`) |
| **Winter `P90` (34.48 HDD)** | −23.6% | −12.9% | −11.1% | **−9.2%** | **+18.3%** (`LGBM_Ann`; EMOS +17.8%) |
| **Summer `P75` (11.27 CDD)** | +55.4% | −22.9% | **−11.9%** | −14.0% | +54.3% (`LGBM_Seas` ≈ EMOS) |
| **Summer `P85` (12.59 CDD)** | +68.2% | −28.7% | **−15.7%** | −19.2% | +24.3% (`LGBM_Seas`) |
| **Summer `P90` (13.81 CDD)** | +86.7% | −33.0% | **−18.1%** | −23.8% | **+24.2%** (`LGBM_Ann`) |

*Relative bias = mean fair-value error / mean realised payoff of the vanilla call.*

* **Short-Horizon Tail Calibration (Winter `D+1`, `P85`):** Raw GEFS has an extreme log-loss (**0.1728**) from overconfident cold misses; calibrated models cut it by **58–59%** (**0.0707–0.0727**).
* **Summer Non-Linearity:** LightGBM clearly outperforms `EMOS_WF` on summer extremes (**+24.2%** vs **+9.0%** `P90` BSS), and `LGBM_Seas` reaches **+38.0%** BSS at `D+7` on `P85`. At `D+1`, EMOS over-corrects and *loses* 26.1% of BSS.
* **Where calibration does not help:** near the money in winter (`P75`) and at `D+7` in winter (BSS −1.3% to −3.2%).
* **Phase 5 insight:** in summer the gain comes from **reliability** (REL 0.020 → 0.004 for `LGBM_Seas` at `P85`); in winter at `P90` it comes from **resolution** (see [§5.1](#51-extended-calibration-diagnostics)).

---

### 4.2 Tail Risk Audit (95% VaR & Expected Shortfall)

Independent of any pricing proxy, the 95% VaR / Expected Shortfall audit checks whether the predictive upper tails reliably bound extreme demand shocks:

| Season (2025) | Model | 95% VaR Breach% *(Target = 5%)* | Pinball 95 Loss | ES Shortfall | Top-5% Shock Breach% | Top-5% Avg Miss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Winter** | `GEFS_Raw` | 24.39% | 0.396 | 0.712 | 51.79% | 0.865 |
| **Winter** | `EMOS_WF_21_24` | 7.58% | 0.246 | **0.314** | 42.86% | 0.411 |
| **Winter** | `LGBM_Ann_21_24` | 7.00% | 0.247 | 0.336 | 35.71% | 0.346 |
| **Winter** | `LGBM_Seas_21_24` | **5.15%** | **0.245** | 0.343 | **26.79%** | **0.231** |
| **Summer** | `GEFS_Raw` | 1.49%* | 0.196 | 0.399 | 16.07%* | 0.119* |
| **Summer** | `EMOS_WF_21_24` | 11.49% | 0.175 | 0.260 | 60.71% | 0.864 |
| **Summer** | `LGBM_Ann_21_24` | **5.88%** | **0.158** | **0.257** | **39.29%** | **0.510** |
| **Summer** | `LGBM_Seas_21_24` | 8.31% | 0.159 | 0.258 | 53.57% | 0.683 |

*\*`GEFS_Raw`'s low summer breach rate is a false-safety artefact of its warm bias (an excessive capital cushion), exposed by the worst proper Pinball Loss (**0.196**) and ES Shortfall (**0.399**).*

---

### 4.3 Economic Value Benchmark & SNR Position Sizing

Calibrated models are benchmarked against a synthetic `GEFS_Raw` market proxy on **Linear Swaps**, **Vanilla `P85` Calls** and **Digital `P85` Calls**. Volatility-scaled **SNR sizing** neutralises noisy low-edge trades and throttles risk in high-uncertainty regimes. New in v2, the last two columns give HAC $t$-statistics (Newey–West, lag 7) before costs and at the highest half-spread of the cost grid (0.50 DD swap, 0.25 DD call, 0.02 digital):

| Instrument & Season (`LGBM_Seas_21_24`) | Sizing | Seasonal Sharpe | Max Drawdown | Break-Even Half-Spread | HAC $t$ | HAC $t$ at max cost |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Winter Linear Swap (`PWHDD`)** | Fixed ($w = \pm 1$) | 6.45 | −16.85 | 1.00 HDD | 4.40 | 2.20 |
| **Winter Linear Swap (`PWHDD`)** | **SNR** ($\frac{\text{edge}}{\hat{\sigma}}$) | **8.30** | **−5.61** *(3.0x lower)* | **1.11 HDD** | **4.79** | **2.94** |
| **Winter Vanilla `P85` Call (`PWHDD`)** | Fixed ($w = \pm 1$) | 2.86 | −5.14 | 0.23 HDD | 1.87 | −0.14 |
| **Winter Vanilla `P85` Call (`PWHDD`)** | **SNR** ($\frac{\text{edge}}{\Delta\hat{\sigma}}$) | **3.75** | **−0.80** *(6.4x lower)* | **0.67 HDD** | **2.45** | **1.82** |
| **Winter Digital `P85` Call (`PWHDD`)** | Fixed ($w = \pm 1$) | 1.57 | −0.729 | 0.023 *(2.3% prob)* | 1.91 | 0.22 |
| **Winter Digital `P85` Call (`PWHDD`)** | **SNR** ($\frac{\text{edge}}{\sqrt{p(1-p)}}$) | **1.83** | **−0.176** *(4.1x lower)* | **0.107** *(10.7% prob)* | **2.07** | **1.78** |
| **Summer Vanilla `P85` Call (`PWCDD`)** | **SNR** ($\frac{\text{edge}}{\Delta\hat{\sigma}}$) | **6.84** | **−8.30** *(vs −10.14 EMOS)* | **1.22 CDD** | 3.05 | 2.77 |
| **Summer Digital `P85` Call (`PWCDD`)** | Fixed ($w = \pm 1$) | 4.27 | −0.455 | 0.077 *(7.7% prob)* | 3.57 | 2.64 |
| **Summer Digital `P85` Call (`PWCDD`)** | **SNR** ($\frac{\text{edge}}{\sqrt{p(1-p)}}$) | **4.50** | **−0.405** | **0.241** *(24.1% prob)* | 3.00 | 2.89 |

* **Binary Payoff Resilience (Digital `P85` Calls):** digital options have discontinuous 0/1 payoffs (infinite gamma at the strike), so fixed sizing suffers whipsaws in winter (`Max DD = −0.72` to `−0.91` per `$1` notional). Scaling by the exact Bernoulli volatility $\sqrt{p(1-p)}$ cuts winter drawdowns by **3.6x–5.6x** and raises the break-even half-spread by **~5–6x** for every calibrated model. **`LGBM_Ann_21_24`** leads winter digital performance (**`1.91`** Sharpe, **`11.9%`** break-even half-spread), ahead of `LGBM_Seas_21_24` (**`1.83`**) and `EMOS_WF_21_24` (**`1.63`**).
* **Summer Bias Monetisation:** Raw GEFS's summer warm bias systematically overprices `P85` heat exceedance probabilities. SNR sizing triples the summer digital break-even half-spread (**`7.7% → 23.5%–24.1%`** of notional), with `LGBM_Seas_21_24` (**`4.50`** Sharpe) and `EMOS_WF_21_24` (**`4.44`**) close together.
* **Phase 5 reality check:** daily PnL is strongly autocorrelated ($\rho_1 = 0.46$–$0.76$ for swaps and calls), so HAC $t$-statistics are about **half** the naive seasonal Sharpe. Swaps survive realistic costs; calls survive them only with SNR sizing; winter digitals are borderline even before costs. Against a biased raw-GEFS proxy, all of these are upper bounds.

![Fixed vs SNR Economic Value PnL (Swaps, Vanilla & Digital P85 Calls)](figures_v2/phase4_economic_value_pnl.png)

---

### 4.4 Fundamental EIA Storage Model & Bcf Attribution

#### Step A — Weekly Degree-Day Forecast Accuracy (Friday `W-7` Run, Test 2025, 51 Weeks)

| Model | `HDD_wk` Bias | `HDD_wk` RMSE *(Skill vs Raw)* | `CDD_wk` Bias | `CDD_wk` RMSE *(Skill vs Raw)* |
| :--- | :---: | :---: | :---: | :---: |
| **`GEFS_Raw`** | −3.501 | 9.104 *(0.0%)* | +5.812 | 9.227 *(0.0%)* |
| **`EMOS_WF_21_24`** | +1.285 | 7.948 *(+12.7%)* | −1.390 | 4.218 *(+54.3%)* |
| **`LGBM_Ann_21_24`** | +1.192 | 7.805 *(+14.3%)* | **−0.222** | 3.725 *(+59.6%)* |
| **`LGBM_Seas_21_24`** | **+1.142** | **7.794** *(+14.4%)* | −0.272 | **3.705** *(+59.8%)* |

#### Step B — Storage Model Selection

**Selection on Validation 2024 (v2, FIX-6):** every specification is fitted on 2021–2023 (154 weeks) with realised ERA5 weather and scored on the 52 weeks of 2024.

| Specification | Val 2024 RMSE (Bcf) | Val Winter RMSE | Val Summer RMSE | Val Bias (Bcf/wk) |
| :--- | :---: | :---: | :---: | :---: |
| **`M0_Baseline`** | 30.10 | 35.55 | 23.49 | −1.14 |
| **`M1_Seas_Interact`** | 28.23 | 35.26 | **19.91** | −3.06 |
| **`M2_Quadratic`** | **26.37** | 32.05 | 20.68 | −3.28 |
| **`M3_Full_Ridge`** | 26.67 | 32.67 | 21.59 | −2.17 |
| **`M2_Pruned` (selected)** | 26.57 | **31.99** | 21.72 | −2.91 |

`M2_Pruned` is retained: it is within 0.2 Bcf of `M2_Quadratic`, has the lowest winter RMSE, beats `M0` by **11.7%**, and drops the insignificant `cdd_sq` term ($p = 0.113$). The choice uses no 2025 information.

**Out-of-sample check on 2025 (Train 206 weeks 2021–2024 → OOS 51 weeks 2025):**

| Specification | Train `Adj-R²` | Train RMSE (Bcf) | OOS `Oracle_ERA5` RMSE | OOS Winter Oracle | OOS Summer Oracle | Weather-only RMSE (`LGBM_Seas`) | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`M0_Baseline`** (Linear + Fourier + `lag2`) | 0.9378 | 22.93 | 26.32 | 28.16 | 25.30 | 11.71 | Underestimates extreme winter draws |
| **`M1_Seas_Interact`** (`+ DD × cos1`) | 0.9480 | 20.86 | 23.32 | 26.02 | 22.53 | 11.64 | `hdd_x_cos1` highly sig. ($t=-4.97$); `cdd` ns |
| **`M2_Quadratic`** (`+ hdd_sq, cdd_sq`) | 0.9536 | 19.70 | 22.50 | 23.87 | 22.26 | 13.31 | `hdd_sq` ($t=-6.20$); `cdd_sq` ns ($p=0.11$) |
| **`M3_Full_Ridge`** (`M1 + M2`, $\alpha=0.54$) | 0.9530 | 19.76 | 22.53 | 23.51 | 23.12 | 13.02 | No gain over the parsimonious quadratic |
| **`M2_Pruned` (selected: `+ hdd_sq` only)** | **0.9533** | **19.82** | **23.03** | **23.42** | **24.33** | 13.24 | **−12.5% OOS RMSE (−16.8% winter) with +1 parameter** |

* **Physical Convexity in `M2_Pruned`:** with `pwhdd_wk = −0.4826` ($t=-3.52$), `pwcdd_wk = −0.9586` ($t=-6.45$), `hdd_sq = −0.3367` ($t=-8.16$) and `storage_lag2_tcf = −18.50` ($t=-3.40$), the marginal heating sensitivity steepens from **−0.82 Bcf/HDD** in shoulder weeks (`50 HDD`) to **−2.17 Bcf/HDD** in severe cold snaps (`250 HDD`), capturing residential furnace ramp-up and production freeze-offs.
* **Structural Supply/Demand Drift:** even under perfect ERA5 weather, `Oracle_ERA5` (M0) has a **−13.0 Bcf/wk** bias in summer 2025 (−10.1 Bcf/wk over the year). The gap is not a weather error but a real non-weather loosening of the balance relative to 2021–2024. It creates accidental error cancellation for raw GEFS in winter and error amplification in summer. A causal 8-week lag-2 rolling background balance reduces the annual cumulative drift from **−514 Bcf → −40 Bcf**, although its phase lag overshoots in fast summer-to-shoulder transitions.
* **Richer models extrapolate a larger offset:** the 2025 oracle bias grows from −10.1 (M0) to −12.8 to −13.1 Bcf/wk for M1–M3.

#### Step C — Pure Weather-Driven Storage Error (`Pred_model − Pred_Oracle_ERA5`, `M2_Pruned`, Test 2025)

Isolating the weather forecast error removes the exogenous 2025 supply/demand shift and gives the Bcf cost of uncalibrated NWP inputs:

| Season (2025) | Model | Weather Bias (Bcf/wk) | Cum. Weather Bias (Bcf) | Weather MAE (Bcf) | MAE Skill% | Weather RMSE (Bcf) | RMSE Skill% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Year (51 wks)** | `GEFS_Raw` | −0.79* | −40.4* | 13.17 | 0.0% | 16.66 | 0.0% |
| **Full Year (51 wks)** | `EMOS_WF_21_24` | **+0.33** | **+16.7** | 8.89 | +32.5% | 13.44 | +19.3% |
| **Full Year (51 wks)** | `LGBM_Seas_21_24` | −0.92 | −46.9 | **8.76** | **+33.5%** | **13.24** | **+20.5%** |
| **Winter (20 wks)** | `GEFS_Raw` | +9.18 | +183.6 | 17.98 | 0.0% | 21.64 | 0.0% |
| **Winter (20 wks)** | `EMOS_WF_21_24` | **−0.16** | **−3.2** | **13.44** | **+25.3%** | 19.38 | +10.5% |
| **Winter (20 wks)** | `LGBM_Seas_21_24` | −1.04 | −20.8 | 13.74 | +23.6% | **19.18** | **+11.4%** |
| **Summer (22 wks)** | `GEFS_Raw` | −10.77 | −237.0 | 10.85 | 0.0% | 12.71 | 0.0% |
| **Summer (22 wks)** | `EMOS_WF_21_24` | +1.18 | +25.9 | 4.96 | +54.3% | 5.87 | +53.8% |
| **Summer (22 wks)** | `LGBM_Seas_21_24` | **−0.75** | **−16.6** | **4.37** | **+59.7%** | **5.34** | **+58.0%** |

*\*The full-year raw GEFS bias looks near zero only because its **+183.6 Bcf** winter bias and **−237.0 Bcf** summer bias cancel over 12 months.*

![EIA Storage Convexity M2_Pruned](figures_v2/phase4_eia_storage_m2_pruned.png)

---

## 5. Phase 5 — Robustness Audit of Test 2025 (New in v2)

Unless stated otherwise, Phase 5 uses the walk-forward models and the forecasts common to all models (1,029 in winter and 1,071 in summer, over 7 leads; 150 winter and 153 summer target days).

### 5.1 Extended Calibration Diagnostics

| Season | Model | LogS | IS80 | Cov50 | Cov80 | Cov90 | PIT mean | PIT var | PIT ≤ .05 | PIT ≥ .95 | KS $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Winter** | `GEFS_Raw` | 2.908 | 9.76 | 0.33 | 0.61 | 0.71 | 0.674 | 0.095 | 4.7% | 24.4% | 0.00 |
| **Winter** | `EMOS_WF_21_24` | **2.142** | 8.07 | 0.51 | 0.78 | 0.86 | 0.510 | 0.088 | 6.2% | 7.6% | 0.35 |
| **Winter** | `LGBM_Ann_21_24` | 2.163 | 8.06 | 0.47 | 0.77 | 0.86 | 0.497 | 0.090 | 6.7% | 7.0% | 0.56 |
| **Winter** | `LGBM_Seas_21_24` | 2.145 | **8.04** | **0.52** | **0.81** | **0.90** | 0.496 | **0.081** | 4.7% | 5.2% | **0.73** |
| **Summer** | `GEFS_Raw` | 3.131 | 9.43 | 0.21 | 0.43 | 0.55 | 0.180 | 0.056 | 43.1% | 1.5% | 0.00 |
| **Summer** | `EMOS_WF_21_24` | 1.812 | 5.21 | 0.46 | 0.75 | 0.86 | 0.589 | 0.085 | 2.6% | 11.5% | 0.00 |
| **Summer** | `LGBM_Ann_21_24` | **1.691** | **4.87** | **0.51** | **0.80** | **0.90** | **0.508** | **0.085** | 4.1% | 5.9% | **0.56** |
| **Summer** | `LGBM_Seas_21_24` | 1.708 | 4.89 | 0.47 | 0.74 | 0.86 | 0.513 | 0.094 | 5.9% | 8.3% | 0.00 |

*Ideal values: coverage 0.50 / 0.80 / 0.90, PIT mean 0.5, PIT variance 1/12 ≈ 0.083, 5% in each tail. IS80: Winkler interval score of the 80% interval.*

* **Winter:** `LGBM_Seas_21_24` is the best calibrated model. **Summer:** `LGBM_Ann_21_24` is; `LGBM_Seas` is slightly under-dispersed (the seasonal variance did not transfer from 2024), and EMOS keeps a residual low bias (PIT mean 0.59).
* **Summer `D+1` remains under-dispersed for every model** (80% coverage 0.60 EMOS, 0.72 `LGBM_Ann`, 0.70 `LGBM_Seas`).
* **Brier decomposition (`BS = REL − RES + UNC`):** in summer, LightGBM cuts the reliability term from 0.020 to 0.004–0.006 at `P85` (EMOS 0.010); in winter, raw GEFS is already reliable at `P85` (REL 0.0014), and the `P90` gain comes from resolution (RES 0.130 → 0.134–0.135).

| PIT, winter 2025 | PIT, summer 2025 |
| :---: | :---: |
| ![PIT winter](figures_v2/phase5_pit_test2025_pwhdd.png) | ![PIT summer](figures_v2/phase5_pit_test2025_pwcdd.png) |

| Central-interval coverage | Reliability of `P85` digital probabilities |
| :---: | :---: |
| ![Coverage](figures_v2/phase5_interval_coverage_test2025.png) | ![Reliability](figures_v2/phase5_reliability_p85_test2025.png) |

### 5.2 Statistical Significance

Skill of $A$ over $B$ on daily CRPS, 95% moving-block bootstrap CI and Diebold–Mariano $p$-value:

| $A$ vs $B$ | Winter skill | Winter 95% CI | Winter DM $p$ | Summer skill | Summer 95% CI | Summer DM $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `EMOS_WF` vs `GEFS_Raw` | 14.5% | [5.9, 22.7] | **0.004** | 39.8% | [24.4, 51.3] | **0.000** |
| `LGBM_Ann` vs `GEFS_Raw` | 13.4% | [4.5, 22.0] | **0.009** | 43.2% | [31.4, 52.1] | **0.000** |
| `LGBM_Seas` vs `GEFS_Raw` | 13.6% | [4.9, 21.8] | **0.007** | 43.3% | [31.1, 52.5] | **0.000** |
| `LGBM_Seas` vs `EMOS_WF` | −1.1% | [−3.5, 1.0] | 0.354 | 5.8% | [0.9, 10.3] | **0.046** |
| `LGBM_Seas` vs `LGBM_Ann` | 0.2% | [−0.5, 0.8] | 0.647 | 0.2% | [−0.8, 1.2] | 0.727 |
| `LGBM_Seas`: WF vs frozen | −0.4% | [−2.2, 1.5] | 0.735 | 1.0% | [−1.7, 3.5] | 0.498 |
| `EMOS`: WF vs frozen | 0.2% | [−1.8, 2.4] | 0.886 | 2.6% | [1.3, 3.8] | **0.003** |

* Every post-processor beats raw GEFS significantly in both seasons, but the winter intervals are wide.
* Among post-processors, **only the summer LightGBM-over-EMOS gap is significant**, and lead by lead only at `D+1` ($p < 0.001$) and `D+2` ($p = 0.003$). In winter, `LGBM_Seas` and EMOS never differ significantly at any lead.
* Seasonal vs annual variance: no significant difference in either season.

### 5.3 Simple Benchmarks

| Model | Winter CRPSS vs Raw | Winter gain of `LGBM_Seas` [95% CI], DM $p$ | Summer CRPSS vs Raw | Summer gain of `LGBM_Seas` [95% CI], DM $p$ |
| :--- | :---: | :---: | :---: | :---: |
| Climatology (ERA5 2021–24, ±10 days) | −171.7% | +68.4% [59.7, 75.0], 0.000 | −37.0% | +58.6% [52.4, 63.5], 0.000 |
| `GEFS_Raw` | 0.0% | +13.6% [4.8, 22.1], 0.007 | 0.0% | +43.3% [31.6, 52.1], 0.000 |
| Debiased GEFS (30-day rolling bias, lag 6) | 10.5% | +3.3% [−3.5, 9.8], 0.368 | 38.1% | +8.4% [0.0, 17.7], 0.074 |
| **Debiased + inflated GEFS** (spread × $k$ per lead) | **11.7%** | +2.0% [−4.4, 8.2], 0.552 | **38.6%** | +7.5% [−0.8, 16.8], 0.102 |
| `EMOS_WF_21_24` | 14.3% | −1.1% [−3.5, 0.9], 0.354 | 39.8% | +5.8% [0.8, 10.1], 0.046 |
| `LGBM_Seas_21_24` | 13.4% | — | 43.3% | — |

* A two-parameter **debiased + spread-inflated GEFS already delivers 87–89% of `LGBM_Seas`'s skill**, and LightGBM's extra gain over it is **not significant** at 5%. Most of the post-processing value is mean debiasing plus spread inflation.
* The fitted inflation factor $k$ falls from 1.70 at `D+1` (both seasons) to 1.15 (winter) and 0.97 (summer) at `D+7`: the raw spread is mostly too small at short leads.

### 5.4 Ensemble-Based Scoring

| Model | Winter Gaussian CRPS | Winter fair ensemble CRPS | Winter obs. above all members | Summer Gaussian CRPS | Summer fair ensemble CRPS | Summer obs. below all members |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `GEFS_Raw` | 1.468 | 1.447 | 17.4% | 1.373 | 1.358 | 31.6% |
| `EMOS_WF_21_24` | 1.258 | 1.227 | 4.2% | 0.826 | 0.808 | 1.4% |
| `LGBM_Ann_21_24` | 1.274 | 1.241 | 4.1% | 0.780 | 0.761 | 2.2% |
| `LGBM_Seas_21_24` | 1.272 | 1.235 | 2.5% | 0.779 | 0.762 | 3.0% |

*Expected share outside the 31 members: 3.1% on each side.*

* The fair ensemble CRPS is 1–3% below the Gaussian CRPS for every model, and the **ranking is unchanged**: the Gaussian assumption does not distort the conclusions.
* The rank-histogram reliability index falls from 0.57 (winter) and 0.98 (summer) for raw GEFS to 0.15–0.29 after calibration.

![Rank histograms](figures_v2/phase5_rank_histograms_test2025.png)

### 5.5 Sensitivity to the Lag of the Bias Memory

`LGBM_Seas` retrained end to end (walk-forward 2021–2024) in three variants:

| Variant | Embargo | Trees | OOF RMSE (°F) | Winter CRPSS | Summer CRPSS | DM vs lag 6 (winter / summer) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Lag 1 (v1 features) | 31 | 106 | 3.187 | 12.3% | 42.4% | −1.2% ($p$=0.16) / −1.5% ($p$=0.17) |
| **Lag 6 (v2)** | **36** | **93** | 3.195 | **13.4%** | **43.3%** | — |
| No rolling memory | 36 | 98 | 3.206 | 13.3% | 39.9% | −0.1% ($p$=0.94) / **−5.9% ($p$=0.019)** |

* The v1 lag-1 features did **not** inflate the Test 2025 scores: the realistic lag-6 model is even slightly better (not significant).
* The bias memory **matters in summer** (removing it costs 5.9% of CRPS) but not in winter.

### 5.6 EIA Storage: Naive Benchmark & Weekly Uncertainty

**Against the five-year average of the same ISO week** (the market's default expectation), RMSE in Bcf (skill vs five-year average):

| Model | Full year (51 wks) | Winter (20 wks) | Summer (22 wks) |
| :--- | :---: | :---: | :---: |
| Five-year average | 43.37 (0.0%) | 63.51 (0.0%) | **20.63 (0.0%)** |
| `M0` + `Oracle_ERA5` | 26.32 (+39.3%) | 28.16 (+55.7%) | 25.30 (−22.7%) |
| `M0` + `LGBM_Seas` | 27.73 (+36.1%) | 30.69 (+51.7%) | 24.77 (−20.1%) |
| `M2_Pruned` + `Oracle_ERA5` | **23.03 (+46.9%)** | 23.42 (+63.1%) | 24.33 (−17.9%) |
| `M2_Pruned` + `GEFS_Raw` | 25.85 (+40.4%) | **22.53 (+64.5%)** | 30.35 (−47.1%) |
| `M2_Pruned` + `EMOS_WF` | 23.38 (+46.1%) | 24.95 (+60.7%) | 22.58 (−9.5%) |
| `M2_Pruned` + `LGBM_Seas` | 24.48 (+43.6%) | 25.80 (+59.4%) | 24.17 (−17.2%) |

* The weather-driven models beat the five-year average by **35–47%** over the year and **52–65%** in winter, but **not in summer**, where the non-weather drift (−13 to −25 Bcf/wk) dominates.
* **Weekly weather uncertainty:** summing the 31 members day by day (instead of $\sqrt{\sum \sigma_d^2}$) gives a spread **1.37–1.39x** larger for winter HDD and **1.57–1.60x** for summer CDD. Daily errors are positively correlated, so the independence assumption understates weekly uncertainty by about 30–40%.
* **Jensen term** of `hdd_sq` ($\mathbb{E}[\mathrm{HDD}^2] = \mu^2 + \sigma^2$): only −0.2 to −0.3 Bcf/wk, negligible.
* **Bcf prediction intervals** (`M2_Pruned`, residual sd 20.3 Bcf): adding the member-based weather variance raises the 80% coverage from 0.65–0.75 to **0.73–0.78** (width 57–59 Bcf). The 50% intervals cover only 43–47% of weeks (23–27% in summer) because of the non-weather bias.

### 5.7 Economic Value under Autocorrelation & Costs

* First-order autocorrelation of daily PnL: **0.46–0.76** for swaps and calls; slightly negative for winter digitals (−0.11 to −0.20).
* HAC $t$-statistics are about half the naive Sharpe (winter swap, SNR, `LGBM_Ann`: 8.3 → 4.9).
* **Swaps** stay significant: $t$ = 4.0–8.2 before costs, 1.9–5.7 at a 0.50 DD half-spread.
* **Vanilla calls** with fixed sizing lose significance from a 0.10 DD half-spread in winter and at 0.25 DD in summer ($t$ = 1.5); **SNR sizing** is the most cost-robust ($t \ge 1.8$ at the highest cost).
* **Winter digitals** are borderline even before costs (fixed sizing: $p$ = 0.16, 0.04, 0.06 for EMOS, `LGBM_Ann`, `LGBM_Seas`).

---

## 6. Operational Synthesis

No single post-processing model dominates every metric, and Phase 5 shows that most differences between post-processors are not significant. Each model still serves a distinct role on an energy trading or risk desk:

| Use case | Recommended | Evidence (Test 2025) | Caveat |
| :--- | :--- | :--- | :--- |
| Daily winter `PWHDD` distribution | `EMOS_WF_21_24` | Best CRPS (14.3% skill), simplest model | Gap to `LGBM_Seas` not significant ($p$ = 0.35) |
| Daily summer `PWCDD` distribution | `LGBM_Ann` (best calibrated) or `LGBM_Seas` | 43.2–43.3% skill; +5.8% over EMOS ($p$ = 0.046) | Edge vanishes by `D+7`; not significant over a debiased + inflated GEFS |
| Winter tail risk (cold snaps) | `LGBM_Seas_21_24` | VaR breach 5.15%, lowest pinball loss, 26.8% top-5% misses | Seasonal variance unstable across years |
| Summer tail risk | `LGBM_Ann_21_24` | Breach 5.88%, lowest pinball loss and ES shortfall | Avoid EMOS (11.5% breaches) |
| Extreme winter digitals (`P90`) | `EMOS_WF` or `LGBM_Ann` | BSS 17.8–18.3% | No gain near the money (`P75`) or at `D+7` |
| Summer options | LightGBM | BSS 24% at `P85`–`P90`, reliability term half of EMOS | EMOS loses 26% BSS at `D+1` (`P85`) |
| Weekly storage, summer | `EMOS_WF` inputs + `M2_Pruned` | Weather-only RMSE −42% to −58% | Still worse than the five-year average |
| Weekly storage, winter | Calibrated inputs + a non-weather model | 59–61% better than the five-year average (`M2_Pruned`) | Raw inputs look better only through error cancellation |

**Four lessons:**
1. The value of post-processing is concentrated at short leads in winter but persists at all leads in summer, because the summer bias grows with lead time.
2. Most of that value is **mean debiasing plus spread inflation**: a two-parameter benchmark delivers almost 90% of the skill.
3. Most of LightGBM's remaining edge comes from the **adaptive bias memory**, which a linear model can also exploit (EMOS+) and which survives a realistic data lag.
4. Better weather inputs translate into better storage forecasts only once the **non-weather component** of the balance is modelled.

---

## 7. Methodological Limitations & Extensions

### Addressed in v2

* ~~Possible operational look-ahead in the rolling features~~ → lagged by 6 days; sensitivity test in [§5.5](#55-sensitivity-to-the-lag-of-the-bias-memory).
* ~~Storage specification chosen on the test year~~ → selected on Validation 2024.
* ~~No uncertainty quantification~~ → block-bootstrap CIs and Diebold–Mariano tests.
* ~~Missing benchmarks~~ → climatology, debiased GEFS, debiased + inflated GEFS, five-year storage average.
* ~~Jensen term and weekly uncertainty ignored~~ → member-based weekly uncertainty, Jensen term quantified, Bcf intervals evaluated.
* ~~Sharpe inflated by autocorrelation, no costs~~ → HAC $t$-statistics and transaction-cost grids.

### Remaining

* **Limited statistical power:** one test year (about 150 days per season, 20–22 storage weeks per season). A longer or rolling-origin evaluation is the most valuable extension.
* **Synthetic vs. live market prices:** economic value is still measured against raw `GEFS_Raw`, not live CME or weather-swap quotes. Reported figures quantify the economic cost of uncalibrated NWP inputs and the drawdown reduction of SNR sizing, not live tradable alpha. A debiased-GEFS proxy would give a fairer test.
* **Gaussian tails & summer `D+1`:** member-based scoring changes no conclusion, but summer `D+1` remains under-dispersed; Student-$t$, quantile regression or ensemble copula coupling are natural next steps.
* **Exogenous fundamentals:** static 2021–2024 OLS intercepts do not track structural shifts in dry gas production, LNG feed gas or power burn; this drift makes every model worse than the five-year average in summer.
* **Representativeness:** ERA5 grid cells instead of settlement stations, UTC days, population (not gas-consumption) weights, 00Z runs only, April and October never scored.

---

## 8. Repository Structure & Quickstart

```text
├── weather_to_gas_pipeline.ipynb      # v1 pipeline (Phases 1–4), kept unchanged for reference
├── weather_to_gas_pipeline_v2.ipynb   # v2 pipeline: FIX-0..6 + Phase 5 robustness audit
├── metrics.py                         # Bias, MAE, RMSE, closed-form Gaussian CRPS
├── data/
│   ├── raw/                           # Cached downloads (ERA5, GEFS, EIA), shared by both notebooks
│   ├── processed/                     # v1 intermediate Parquet tables
│   └── processed_v2/                  # v2 intermediate Parquet tables
├── figures/                           # v1 figures
├── figures_v2/
│   ├── phase4_economic_value_pnl.png         # Fixed vs SNR cumulative PnL
│   ├── phase4_eia_background_balance.png     # Causal 8w lag-2 background balance
│   ├── phase4_eia_storage_m2_pruned.png      # Realised 2025 EIA ΔStock vs M0 & M2_Pruned
│   ├── phase5_pit_test2025_pwhdd.png         # PIT by lead, winter 2025
│   ├── phase5_pit_test2025_pwcdd.png         # PIT by lead, summer 2025
│   ├── phase5_interval_coverage_test2025.png # Central-interval coverage
│   ├── phase5_reliability_p85_test2025.png   # Reliability of P85 digital probabilities
│   └── phase5_rank_histograms_test2025.png   # Rank histograms
├── report/
│   ├── rapport.tex                    # LaTeX technical report (v2)
│   ├── report.pdf                     # Compiled report
│   ├── figures/                       # Images used by the report
│   └── v1/                            # Previous version of the report
├── report_assets/                     # Markdown export of the v1 notebook and its figures
├── docs/                              # Development conversation log
├── requirements.txt
├── README.md                          # v1 README
└── README_v2.md                       # This file
```

### Quickstart

```bash
git clone https://github.com/bryandjoufack/us-gas-weather-postprocessing.git
cd us-gas-weather-postprocessing
pip install -r requirements.txt
jupyter lab weather_to_gas_pipeline_v2.ipynb
```

With the raw data already cached in `data/raw`, the v2 notebook runs end to end in about two minutes. On a fresh clone, the first run downloads ERA5 (Open-Meteo), GEFS (Dynamical.org Zarr) and the EIA history file.

To rebuild the technical report (run twice for cross-references):

```bash
cd report
pdflatex -jobname=report rapport.tex
pdflatex -jobname=report rapport.tex
```

**`requirements.txt`:**
```text
numpy>=1.24
pandas>=2.0
pyarrow>=12.0
requests>=2.31
xarray>=2023.6
zarr>=2.16
scipy>=1.10
scikit-learn>=1.3
lightgbm>=4.0
statsmodels>=0.14
matplotlib>=3.7
seaborn>=0.12
xlrd>=2.0.1
jupyterlab>=4.0
```

### Reproducibility notes

* The GEFS source (`latest.zarr`) is not versioned, and the EIA history file is revised weekly (here as of 10 December 2026).
* Seeds: LightGBM and the bootstrap use seed 42.
* The v1 and v2 notebooks never overwrite each other's outputs (FIX-0).
