# Probabilistic Weather Post-Processing & US Natural Gas Storage Modeling

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-4.x-brightgreen)
![SciPy](https://img.shields.io/badge/SciPy-Optimization%20%26%20Stats-orange)
![Statsmodels](https://img.shields.io/badge/Statsmodels-Econometrics-blueviolet)
![Status](https://img.shields.io/badge/Validation-Strict%20Walk--Forward%20OOS-success)

An end-to-end, leak-free quantitative research pipeline that post-processes **NOAA GEFS** ensemble temperature forecasts against **ERA5** ground-truth reanalysis (**2021–2025**) to generate CRPS-calibrated **Population-Weighted Degree Day (`PWHDD` / `PWCDD`)** distributions, audits tail risk and synthetic weather derivative pricing (**Linear Swaps, Vanilla Bachelier Calls & Digital Calls**), and translates 7-day weather forecasts directly into **EIA Lower 48 weekly working gas storage** changes (in **Bcf**).

---

## Table of Contents

1. [Motivation & Desk Context](#1-motivation--desk-context)
2. [Data Sources & Anti-Leakage Design](#2-data-sources--anti-leakage-design)
3. [Pipeline Architecture & Methodology](#3-pipeline-architecture--methodology)
4. [Empirical Results (Out-of-Sample Test 2025)](#4-empirical-results-out-of-sample-test-2025)
   - [4.1 Extreme Weather Derivative Pricing (Bachelier)](#41-extreme-weather-derivative-pricing-bachelier)
   - [4.2 Tail Risk Audit (95% VaR & Expected Shortfall)](#42-tail-risk-audit-95-var--expected-shortfall)
   - [4.3 Economic Value Benchmark & SNR Position Sizing](#43-economic-value-benchmark--snr-position-sizing)
   - [4.4 Fundamental EIA Storage Model & Bcf Attribution](#44-fundamental-eia-storage-model--bcf-attribution)
5. [Operational Synthesis](#5-operational-synthesis)
6. [Methodological Limitations & Extensions](#6-methodological-limitations--extensions)
7. [Repository Structure & Quickstart](#7-repository-structure--quickstart)

---

## 1. Motivation & Desk Context

Weather is the dominant short-term demand driver in the US natural gas market, governing residential/commercial heating load (`PWHDD`) in winter and gas-fired power burn (`PWCDD`) in summer. However, raw Numerical Weather Prediction (NWP) ensembles such as **NOAA GEFS** suffer from two well-documented flaws:

* **Systematic Seasonal Bias:** Raw GEFS exhibits a persistent warm bias—under-forecasting winter `PWHDD` and over-forecasting summer `PWCDD`. While random daily noise partially cancels over a week, systematic bias compounds linearly ($\times 7$) across a weekly EIA storage window.
* **Severe Under-Dispersion:** Raw ensemble spread underestimates true forecast uncertainty, especially at short horizons (`D+1`, `D+2`) and during extreme regimes, causing heavy 95% VaR breach rates and mispriced out-of-the-money weather options.

This project builds a complete quantitative bridge from raw NWP ensemble outputs to calibrated predictive distributions, risk-managed derivative valuation, and physical natural gas storage forecasts in **Bcf**.

---

## 2. Data Sources & Anti-Leakage Design

| Dataset | Role | Granularity & Horizon | Period |
| :--- | :--- | :--- | :--- |
| **NOAA GEFS (00Z Runs)** | Raw NWP ensemble forecasts (mean & spread) | Daily, `lead_days = 1..7` | 2021–2025 |
| **ERA5 Reanalysis** | Ground-truth realized temperatures (`PWHDD`, `PWCDD`) | Daily national population-weighted index | 2021–2025 |
| **EIA Weekly Natural Gas Storage** | Physical Lower 48 working gas stocks (`ngshistory.xls`) | Weekly (Sat–Fri EIA week, in Bcf) | 2021–2025 |

### Strict Walk-Forward & Causality Guardrails
* **Temporal Split:** All post-processing parameters, variance calibrators, historical option strikes (`P75`/`P85`/`P90`), and EIA storage OLS coefficients are fitted strictly on **Train (2021–2024)** and evaluated out-of-sample on **Test (2025)**.
* **Stress-Test Regime (2025):** Out-of-sample year 2025 experienced unusually frequent climate extremes: 2021–2024 historical `P90` thresholds were breached **18.8%** of the time in Winter (`PWHDD > 34.48`) and **20.3%** in Summer (`PWCDD > 13.81`)—nearly **2x** climatological frequency.
* **Non-Overlapping Economic Evaluation:** Daily PnL streams are aggregated by settled `target_date` (one observation per calendar day) to prevent horizon-overlap Sharpe inflation.
* **Exact EIA Calendar Alignment (Zero Look-Ahead):** Each EIA week ending Friday $W$ spans Saturday $W-6$ through Friday $W$. The Friday $W-7$ (`00Z`) GEFS run covers `lead_days = 1..7`—matching 100% of the physical EIA week **7 days before week-end** and **13 days before Thursday's 10:30 AM ET EIA release**. Accordingly, storage-level conditioning uses **`storage_lag2`** (`shift(2)`), the most recent report officially published by Thursday $W-8$.

---

## 3. Pipeline Architecture & Methodology

```text
NOAA GEFS (00Z Runs, D+1..D+7) + ERA5 Reanalysis (2021–2025)
        │
        ▼
[Phase 1–2] Walk-Forward Probabilistic Post-Processing (Train 2021–2024 → Test 2025)
    ├── GEFS_Raw        : Raw ensemble mean & spread (uncalibrated benchmark)
    ├── EMOS_WF_21_24   : CRPS-minimized Ensemble Model Output Statistics (L-BFGS-B)
    ├── LGBM_Ann_21_24  : LightGBM mean debiasing + annual variance calibration
    └── LGBM_Seas_21_24 : LightGBM mean debiasing + seasonal variance calibration
        │
        ├──▶ [Phase 3] Weather Derivatives Valuation & Tail Risk Audit
        │        • Digital & Vanilla Bachelier Calls at historical P75 / P85 / P90 strikes
        │        • 95% VaR, Expected Shortfall, Pinball Loss & Top-5% extreme shock audit
        │        • Economic Value Backtest vs GEFS_Raw (Swaps, Vanilla & Digital P85 Calls; Fixed vs SNR)
        │
        └──▶ [Phase 4] Fundamental Bridge to EIA Lower 48 Weekly Storage (Bcf)
                 • Weekly aggregation (Friday W-7 run → 206 Train wks / 51 OOS Test wks)
                 • Model selection A/B test (Linear vs Seasonal Interaction vs Quadratic vs Ridge)
                 • Selected M2_Pruned OLS (+hdd_sq convexity) & Pure Weather Bcf Attribution
                 • Causal 8-week Rolling Background Balance (lag-2) structural drift diagnostic
```

### Core Mathematical Formulations

#### 1. Probabilistic Post-Processing (Phase 2)

Predictive distributions are modeled as $`\mathcal{N}(\hat{\mu}_{t,h}, \hat{\sigma}_{t,h}^2)`$ for each lead horizon $`h \in \{1,\dots,7\}`$.
* **`EMOS_WF_21_24`** fits affine location and scale parameters by direct **CRPS minimization** via `SciPy` (`L-BFGS-B`).
* **`LGBM_Ann_21_24` / `LGBM_Seas_21_24`** learn non-linear mean bias corrections via LightGBM and calibrate predictive standard deviations $\hat{\sigma}$ either annually (`Ann`) or conditionally by season (`Seas`).

#### 2. Bachelier Vanilla & Digital Call Valuation (Phase 3)

Under $\mathcal{N}(\hat{\mu}, \hat{\sigma}^2)$, the fair values of a Vanilla degree-day Call $C$ and a Digital Call $D$ (paying `$1` if $Y > K$) at strike $K$ are:

```math
C(\hat{\mu}, \hat{\sigma}; K) = (\hat{\mu} - K)\,\Phi(d) + \hat{\sigma}\,\phi(d), \qquad D(\hat{\mu}, \hat{\sigma}; K) = \Phi(d), \qquad d = \frac{\hat{\mu} - K}{\hat{\sigma}}
```

where $\Phi(\cdot)$ and $\phi(\cdot)$ denote the standard normal CDF and PDF, and $\Delta = \Phi(d) = p$ gives the digital exceedance probability.

#### 3. Signal-to-Noise Ratio (SNR) Position Sizing (Phase 3)

To isolate the risk-management value of calibrated uncertainty $\hat{\sigma}$ relative to naive fixed sizing ($w = \pm 1$), positions scale linearly with risk-adjusted conviction:

```math
w = \mathrm{clip}\left(\frac{\mathrm{FV}_{\mathrm{model}} - \mathrm{Price}_{\mathrm{market}}}{\sigma_{\mathrm{scale}}},\; -2.5,\; 2.5\right)
```

where $\sigma_{\mathrm{scale}}$ matches each payoff's local volatility:
* **Linear Swap:** $\sigma_{\mathrm{scale}} = \hat{\sigma}$
* **Vanilla `P85` Call:** $\sigma_{\mathrm{scale}} = \max(\Delta \cdot \hat{\sigma},\; 0.15)$
* **Digital `P85` Call:** $\sigma_{\mathrm{scale}} = \max(\sqrt{p(1 - p)},\; 0.05)$ *(exact Bernoulli payoff standard deviation, floored to prevent tail blow-up)*

#### 4. Physical EIA Weekly Storage Model — `M2_Pruned` (Phase 4)

Selected after out-of-sample A/B testing across linear, seasonal-interaction, full quadratic, and Ridge specifications:

```math
\Delta \mathrm{Stock}_w = \beta_0 + \beta_{\mathrm{HDD}}\,\mathrm{PWHDD}_w + \beta_{\mathrm{CDD}}\,\mathrm{PWCDD}_w + \gamma_{\mathrm{HDD}}\,\frac{\mathrm{PWHDD}_w^2}{100} + \sum_{k=1}^{2}\left(a_k \sin \omega_k t + b_k \cos \omega_k t\right) + \beta_{\mathrm{lvl}}\,\mathrm{Stock}_{w-2}^{\mathrm{Tcf}} + \varepsilon_w
```

---

## 4. Empirical Results (Out-of-Sample Test 2025)

### 4.1 Extreme Weather Derivative Pricing (Bachelier)

Raw GEFS severely underprices winter cold calls (**-23.6%** at `P90`) and massively overprices summer heat calls (**+86.7%** at `P90`). Post-processing slashes pricing bias by **3x–5x**:

| Season & Historical Strike (2021–2024) | `GEFS_Raw` Rel. Bias | `EMOS_WF` Rel. Bias | `LGBM_Ann` Rel. Bias | `LGBM_Seas` Rel. Bias | Best BSS% vs Raw |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Winter `P75` (28.91 HDD)** | -12.6% | -2.8% | -2.9% | **-1.8%** | — |
| **Winter `P85` (32.01 HDD)** | -17.4% | -6.8% | -7.0% | **-5.5%** | +4.2% (`EMOS_WF`) |
| **Winter `P90` (34.48 HDD)** | -23.6% | -12.9% | -13.2% | **-11.3%** | **+17.8%** (`EMOS_WF`) |
| **Summer `P75` (11.27 CDD)** | +55.4% | -22.9% | **-11.7%** | -13.9% | — |
| **Summer `P85` (12.59 CDD)** | +68.2% | -28.7% | **-15.4%** | -19.1% | +21.6% (`LGBM_Seas`) |
| **Summer `P90` (13.81 CDD)** | +86.7% | -33.0% | **-17.8%** | -23.5% | **+23.0%** (`LGBM_Ann`) |

* **Short-Horizon Tail Calibration (Winter `D+1`, `P85`):** Raw GEFS suffers extreme Log-Loss (**0.1728**) from overconfident cold misses; calibrated models cut it by **-58%** (**0.0726–0.0730**).
* **Summer Non-Linearity:** LightGBM models significantly outperform `EMOS_WF` in summer extremes (e.g., **+23.0%** vs **+9.0%** `P90` BSS, and **+36.7%** BSS at `D+7` `P85` for `LGBM_Seas`).

---

### 4.2 Tail Risk Audit (95% VaR & Expected Shortfall)

Independent of any pricing proxy, the 95% VaR / Expected Shortfall audit evaluates whether predictive upper tails reliably bound extreme demand shocks:

| Season (2025) | Model | 95% VaR Breach% *(Target = 5%)* | Pinball 95 Loss | ES Shortfall | Top-5% Shock Breach% | Top-5% Avg Miss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Winter** | `GEFS_Raw` | 24.39% | 0.396 | 0.712 | 51.79% | 0.865 |
| **Winter** | `EMOS_WF_21_24` | 7.58% | **0.246** | 0.314 | 42.86% | 0.411 |
| **Winter** | `LGBM_Ann_21_24` | 7.78% | 0.252 | 0.321 | 44.64% | 0.449 |
| **Winter** | `LGBM_Seas_21_24` | **5.93%** | 0.247 | **0.279** | **33.93%** | **0.286** |
| **Summer** | `GEFS_Raw` | 1.49%* | 0.196 | 0.399 | 16.07%* | 0.119* |
| **Summer** | `EMOS_WF_21_24` | 11.49% | 0.175 | 0.260 | 60.71% | 0.864 |
| **Summer** | `LGBM_Ann_21_24` | **6.44%** | **0.157** | **0.195** | **37.50%** | **0.487** |
| **Summer** | `LGBM_Seas_21_24` | 8.96% | 0.160 | 0.212 | 53.57% | 0.652 |

*\*`GEFS_Raw`'s low summer breach rate is a false-safety artifact of its warm bias (excessive capital cushion), immediately exposed by having the worst proper Pinball Loss (**0.196**) and ES Shortfall (**0.399**).*

---

### 4.3 Economic Value Benchmark & SNR Position Sizing

Benchmarking calibrated models against a synthetic `GEFS_Raw` market proxy across **Linear Swaps**, **Vanilla `P85` Calls**, and **Digital `P85` Calls** demonstrates how volatility-scaled **SNR sizing** neutralizes noisy low-edge trades and throttles risk during high-uncertainty regimes (`D+6`/`D+7` or volatile weather patterns):

| Instrument & Season (`LGBM_Seas_21_24`) | Sizing | Seasonal Sharpe | Max Drawdown | Break-Even Half-Spread |
| :--- | :--- | :---: | :---: | :---: |
| **Winter Linear Swap (`PWHDD`)** | Fixed ($w = \pm 1$) | 5.59 | -15.92 | 0.88 HDD |
| **Winter Linear Swap (`PWHDD`)** | **SNR** ($\frac{\text{edge}}{\hat{\sigma}}$) | **7.70** | **-5.13** *(3.1x lower)* | **1.07 HDD** |
| **Winter Vanilla `P85` Call (`PWHDD`)** | Fixed ($w = \pm 1$) | 2.57 | -4.15 | 0.18 HDD |
| **Winter Vanilla `P85` Call (`PWHDD`)** | **SNR** ($\frac{\text{edge}}{\Delta\hat{\sigma}}$) | **3.46** | **-0.77** *(5.4x lower)* | **0.61 HDD** |
| **Winter Digital `P85` Call (`PWHDD`)** | Fixed ($w = \pm 1$) | 1.28 | -0.830 | 0.018 *(1.8% prob)* |
| **Winter Digital `P85` Call (`PWHDD`)** | **SNR** ($\frac{\text{edge}}{\sqrt{p(1-p)}}$) | **1.76** | **-0.167** *(5.0x lower)* | **0.104** *(10.4% prob)* |
| **Summer Vanilla `P85` Call (`PWCDD`)** | **SNR** ($\frac{\text{edge}}{\Delta\hat{\sigma}}$) | **6.73** | **-7.98** *(vs -10.14 EMOS)* | **1.25 CDD** |
| **Summer Digital `P85` Call (`PWCDD`)** | Fixed ($w = \pm 1$) | 4.27 | -0.455 | 0.077 *(7.7% prob)* |
| **Summer Digital `P85` Call (`PWCDD`)** | **SNR** ($\frac{\text{edge}}{\sqrt{p(1-p)}}$) | **4.42** | **-0.427** | **0.232** *(23.2% prob)* |

* **Binary Payoff Resilience (Digital `P85` Calls):** Because digital options have discontinuous 0/1 payoffs (infinite gamma at the strike), fixed sizing suffers severe whipsaws in Winter (`Max DD = -0.785` to `-0.909` per `$1` notional). Scaling by exact Bernoulli volatility $\sqrt{p(1-p)}$ slashes Winter drawdown by **4.2x–5.6x** and boosts Break-Even Half-Spread by **~6x** across all calibrated models, with **`LGBM_Ann_21_24`** leading Winter Digital performance (**`1.82`** Sharpe, **`11.6%`** BE half-spread) ahead of `LGBM_Seas_21_24` (**`1.76`**) and `EMOS_WF_21_24` (**`1.63`**).
* **Summer Bias Monetization:** Raw GEFS's summer warm bias systematically overprices `P85` heat exceedance probabilities; SNR sizing triples Summer Digital Break-Even Half-Spreads (**`7.7% → 23.2%–23.5%`** of notional), with `EMOS_WF_21_24` (**`4.44`** Sharpe) and `LGBM_Seas_21_24` (**`4.42`** Sharpe) performing virtually identically.

![Fixed vs SNR Economic Value PnL (Swaps, Vanilla & Digital P85 Calls)](figures/phase4_economic_value_pnl.png)

---

### 4.4 Fundamental EIA Storage Model & Bcf Attribution

#### Step A — Weekly Degree-Day Forecast Accuracy (Friday `W-7` Run, Test 2025, 51 Weeks)

| Model | `HDD_wk` Bias | `HDD_wk` RMSE *(Skill vs Raw)* | `CDD_wk` Bias | `CDD_wk` RMSE *(Skill vs Raw)* |
| :--- | :---: | :---: | :---: | :---: |
| **`GEFS_Raw`** | -3.501 | 9.104 *(0.0%)* | +5.812 | 9.227 *(0.0%)* |
| **`EMOS_WF_21_24`** | +1.285 | **7.948** *(+12.7%)* | -1.390 | 4.218 *(+54.3%)* |
| **`LGBM_Ann_21_24`** | +1.059 | 8.052 *(+11.6%)* | **-0.185** | 3.968 *(+57.0%)* |
| **`LGBM_Seas_21_24`** | **+1.007** | 8.041 *(+11.7%)* | -0.236 | **3.951** *(+57.2%)* |

#### Step B — Physical Storage Model Selection A/B Test (Train: 206 Weeks 2021–2024 → OOS: 51 Weeks 2025)

| Specification | Train `Adj-R²` | Train RMSE (Bcf) | OOS `Oracle_ERA5` RMSE | OOS Winter Oracle | OOS Summer Oracle | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`M0_Baseline`** (Linear + Fourier + `lag2`) | 0.9378 | 22.93 | 26.32 | 28.16 | 25.30 | Underestimates extreme winter draws |
| **`M1_Seas_Interact`** (`+ DD × cos1`) | 0.9480 | 20.86 | 23.32 | 26.02 | 22.53 | `hdd_x_cos1` highly sig. ($t=-4.97$); `cdd` ns |
| **`M2_Quadratic`** (`+ hdd_sq, cdd_sq`) | 0.9536 | 19.70 | 22.50 | 23.87 | 22.26 | `hdd_sq` ($t=-6.20$); `cdd_sq` ns ($p=0.11$) |
| **`M3_Full_Ridge`** (`M1 + M2`, $\alpha=0.54$) | 0.9530 | 19.76 | 22.53 | 23.51 | 23.12 | No gain over parsimonious quadratic |
| **`M2_Pruned` (Selected: `+ hdd_sq` only)** | **0.9533** | **19.82** | **23.03** | **23.42** | **24.33** | **-12.5% OOS RMSE (-16.8% Winter) with +1 param** |

* **Physical Convexity in `M2_Pruned`:** With `pwhdd_wk = -0.4826` ($t=-3.52$), `pwcdd_wk = -0.9586` ($t=-6.45$), `hdd_sq = -0.3367` ($t=-8.16$), and `storage_lag2_tcf = -18.50` ($t=-3.40$), marginal heating sensitivity steepens from **-0.82 Bcf/HDD** in shoulder weeks (`50 HDD`) to **-2.17 Bcf/HDD** during severe winter cold snaps (`250 HDD`), capturing residential furnace ramp-up and production freeze-offs.
* **Structural Supply/Demand Drift Discovery:** Even under perfect ERA5 weather, `Oracle_ERA5` displays a **-13.0 Bcf/wk** bias in 2025—proving that the gap is not model misspecification, but a real non-weather supply/demand loosening relative to 2021–2024. This drift creates accidental error cancellation for raw GEFS in winter and error amplification in summer. A causal 8-week lag-2 rolling background balance reduces annual cumulative drift from **-514 Bcf → -40 Bcf**, though its phase lag introduces seasonal overshoot during rapid summer-to-shoulder transitions.

#### Step C — Pure Weather-Driven Storage Error (`Pred_model − Pred_Oracle_ERA5`, `M2_Pruned`, Test 2025)

Isolating pure weather forecast error removes exogenous 2025 supply/demand shifts and quantifies the exact Bcf cost of uncalibrated NWP inputs:

| Season (2025) | Model | Weather Bias (Bcf/wk) | Cum. Weather Bias (Bcf) | Weather MAE (Bcf) | MAE Skill% | Weather RMSE (Bcf) | RMSE Skill% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Year (51 wks)** | `GEFS_Raw` | -0.79* | -40.4* | 13.17 | 0.0% | 16.66 | 0.0% |
| **Full Year (51 wks)** | `EMOS_WF_21_24` | **+0.33** | **+16.7** | **8.89** | **+32.5%** | **13.44** | **+19.3%** |
| **Full Year (51 wks)** | `LGBM_Seas_21_24` | -0.72 | -37.0 | 9.26 | +29.7% | 14.01 | +15.9% |
| **Winter (20 wks)** | `GEFS_Raw` | +9.18 | +183.6 | 17.98 | 0.0% | 21.64 | 0.0% |
| **Winter (20 wks)** | `EMOS_WF_21_24` | **-0.16** | **-3.2** | **13.44** | **+25.3%** | **19.38** | **+10.5%** |
| **Winter (20 wks)** | `LGBM_Seas_21_24` | -0.52 | -10.5 | 14.75 | +18.0% | 20.43 | +5.6% |
| **Summer (22 wks)** | `GEFS_Raw` | -10.77 | -237.0 | 10.85 | 0.0% | 12.71 | 0.0% |
| **Summer (22 wks)** | `EMOS_WF_21_24` | +1.18 | +25.9 | 4.96 | +54.3% | 5.87 | +53.8% |
| **Summer (22 wks)** | `LGBM_Seas_21_24` | **-0.80** | **-17.7** | **4.62** | **+57.5%** | **5.69** | **+55.2%** |

*\*Full-year raw GEFS bias appears near zero only because its **+183.6 Bcf** winter bias and **-237.0 Bcf** summer bias cancel over 12 months.*

![EIA Storage Convexity M2_Pruned](figures/phase4_eia_storage_m2_pruned.png)

---

## 5. Operational Synthesis

No single post-processing model dominates every metric—each serves a distinct role on an energy trading or risk desk:

* **`EMOS_WF_21_24`** excels at **linear winter mean forecasting**, delivering the lowest winter storage MAE/RMSE (**13.44 / 19.38 Bcf**, **+25.3%** MAE skill) and strongest winter `P90` Brier Skill Score (**+17.8%**).
* **`LGBM_Seas_21_24` & `LGBM_Ann_21_24`** lead on **tail-risk, non-linear option payoffs & summer regimes**—delivering calibrated winter 95% VaR (**5.93%** vs **5.0%** target), the lowest winter option pricing bias, superior risk-adjusted returns on Winter Digital `P85` Calls (**1.82** / **1.76** vs **1.63** EMOS) and Summer Vanilla `P85` Calls (**6.73** Sharpe), and a **-55.2%** reduction in summer weather-driven storage RMSE (**5.69 Bcf**).

---

## 6. Methodological Limitations & Extensions

* **Synthetic vs. Live Market Prices:** Economic value backtests benchmark calibrated distributions against raw `GEFS_Raw` rather than live CME Henry Hub or weather-swap order books. Reported Sharpe ratios quantify the *economic cost of uncalibrated NWP inputs* and the *drawdown reduction of SNR sizing*, not live tradable alpha.
* **Gaussian Tail Assumption:** Bachelier option valuation assumes Gaussian predictive errors. Extending to Student-$t$ or quantile-regression distributions would address residual winter call underpricing during polar vortex events.
* **Jensen's Inequality in Non-Linear Storage Mapping:** Under `M2_Pruned`, $\mathbb{E}[\text{HDD}^2] = \hat{\mu}^2 + \hat{\sigma}^2$. Plugging in $\hat{\mu}^2$ alone omits predictive variance $\hat{\sigma}^2$; integrating full calibrated weekly variance (accounting for multi-day error autocorrelation) is a natural next step.
* **Exogenous Fundamentals:** Static 2021–2024 OLS intercepts do not track structural shifts in dry gas production, LNG feedgas exports, or solar/wind power generation; live deployment pairs weather-driven models with weekly fundamental balance feeds.

---

## 7. Repository Structure & Quickstart

```text
├── notebooks/
│   └── weather_to_gas_pipeline.ipynb     # End-to-end research pipeline (Phases 1–4)
├── figures/
│   ├── phase4_economic_value_pnl.png     # Fixed vs SNR cumulative PnL (Swaps, Vanilla & Digital P85 Calls)
│   ├── phase4_eia_background_balance.png # Causal 8w lag-2 Background Balance diagnostic
│   └── phase4_eia_storage_m2_pruned.png  # Realized 2025 EIA ΔStock vs M0 & M2_Pruned
├── requirements.txt
└── README.md
```

### Quickstart

```bash
git clone https://github.com/bryandjoufack/us-gas-weather-postprocessing.git
cd us-gas-weather-postprocessing
pip install -r requirements.txt
jupyter lab notebooks/weather_to_gas_pipeline.ipynb
```

**`requirements.txt`:**
```text
numpy>=1.24
pandas>=2.0
scipy>=1.10
scikit-learn>=1.3
lightgbm>=4.0
statsmodels>=0.14
matplotlib>=3.7
xlrd>=2.0.1
```