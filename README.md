# Football Transfer Fee Prediction

A machine learning project for predicting European football transfer fees using historical transfer records and UEFA league coefficients. This repository currently implements a **clean, leak-free temporal XGBoost baseline** and lays the groundwork for integrating multi-season on-pitch player statistics and position-specific sub-models (Mixture of Experts).

---

## Project Structure

| File | Description |
| :--- | :--- |
| `eda.ipynb` | End-to-end data cleaning, feature engineering, leak-free preprocessing, XGBoost training, and evaluation |
| `transfers.csv` | Raw transfer dataset (`70,006` rows, seasons `2009–2021`) across 7 European leagues (`GB1`, `ES1`, `IT1`, `L1`, `FR1`, `PO1`, `NL1`) |
| `uefa_league_coefficients_2008_09_to_2020_21.csv` | Seasonal UEFA country/league coefficients (`2008–2020`) used as lagged (`season - 1`) league strength features |
| `transfers_cleaned.csv` | Generated output containing `10,898` deduplicated paid transfers with standardized `from_team_*` and `to_team_*` fields |

---

## Methodology

### 1. Data Cleaning & Deduplication
* Filtered to paid transfers (`transfer_fee_amnt > 0` and non-null), removing free transfers and missing-fee records.
* Standardized buying (`to_team_*`) and selling (`from_team_*`) club fields using the raw `dir` (`in` / `left`) direction flag.
* Deduplicated on `transfer_id` so transfers recorded from both clubs' perspectives appear once (`10,898` unique paid transfers: `9,202` permanent + `1,696` paid loans, controlled via `INCLUDE_LOANS`).
* Dropped zero-variance columns (`is_free`, `is_loan_end`, `is_retired`) and raw identifier/name fields.

### 2. Feature Engineering (Zero Leakage)
* **Target:** `transformed_transfer_fee_amnt = log1p(transfer_fee_amnt)` to handle heavy right-skew in transfer fees.
* **Buying & Selling Leagues:** Built a `(season, team_id) -> league` lookup from the full raw dataset before filtering to accurately assign both `from_league` and `to_league` (`OTHER` for clubs outside the 7 scraped leagues).
* **Lagged UEFA Coefficients:** Mapped previous-season (`season - 1`) coefficients to `selling_league_coeff`, `buying_league_coeff`, and `league_coeff_diff = buying - selling`.
* **Transfer Context:** Added `is_domestic` (`from_team_country == to_team_country`), `is_loan`, `window` (`s` / `w`), `player_age`, and `player_pos`.
* **Native Missing-Value Handling:** Preserved missing `market_val_amnt` (~16.5% of rows) and `player_age` as `NaN` for XGBoost's native missing-value splits rather than imputing `0` before `log1p`, alongside an `is_market_val_missing` flag.

### 3. Temporal Validation & Leak-Free Preprocessing
To reflect real-world forecasting under transfer-market inflation and avoid temporal leakage:
* **Train:** Seasons `2009–2017` (`7,638` rows — 70.1%)
* **Validation (early stopping):** Season `2018` (`1,023` rows — 9.4%)
* **Test (held-out evaluation):** Seasons `2019–2021` (`2,237` rows — 20.5%)

All encoders (`TargetEncoder` with 5-fold CV for `player_nation`, `from_team_id`, `to_team_id`, `from_team_country`, `to_team_country`; `OneHotEncoder` for `from_league`, `to_league`, `window`, `player_pos`) are fit **strictly on `X_train`** inside a scikit-learn `ColumnTransformer`.

---

## Baseline Results

Evaluated in both **log space** (`log1p(fee)`) and **real Euro space** (`expm1(y_pred)`):

| Split / Benchmark | MAE (log) | RMSE (log) | R² (log) | Median AE (€) | Within ±50% |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** *(2009–2017)* | 0.5631 | 0.7970 | 0.7402 | €605,253 | 60.2% |
| **Validation** *(2018)* | 0.6927 | 0.9386 | 0.6595 | €1,042,584 | 51.2% |
| **Test** *(2019–2021)* | **0.7391** | **0.9834** | **0.6266** | **€1,191,529** | **48.2%** |
| *Zero-ML Reference (`fee = market_val`, Test w/ MV)* | *0.8427* | *1.2071* | *0.4356* | *€1,700,000* | *47.6%* |

### Key EDA Finding
* **Market-value calibration drift:** Testing `log(transfer_fee / market_val)` directly as a target revealed strong temporal drift in Transfermarkt valuations across the dataset—mean `log(fee / market_val)` shifted steadily from `+1.55` (~4.7×) in `2009` down to `-0.06` in `2019` and `-0.26` during the `2020–2021` COVID windows. Predicting `log1p(transfer_fee_amnt)` directly avoids this calibration shift while retaining transfers with missing market values.

---

## Getting Started

### Prerequisites
* Python 3.10+
* Packages:
  ```bash
  pip install numpy pandas matplotlib scikit-learn xgboost jupyter
  ```

### Running the Notebook
1. Ensure `transfers.csv` and `uefa_league_coefficients_2008_09_to_2020_21.csv` are in the project root.
2. Open and run `eda.ipynb` top-to-bottom (`Restart & Run All`).
3. Toggle `INCLUDE_LOANS = False` in Cell 1 to train/evaluate strictly on permanent transfers.

---

## Roadmap

1. **Phase 1 — Maximize `transfers.csv` Signal**
   * Evaluate permanent-only (`INCLUDE_LOANS = False`) against the `fee = market_val` benchmark.
   * Engineer strictly past-only (`< season`) player transfer history (prior fee, career move count) and rolling club spending/selling power.
   * Benchmark XGBoost against CatBoost and LightGBM on the same temporal split.
2. **Phase 2 — Integrate 3-Season On-Pitch Player Stats**
   * Source and join historical player-season stats (minutes played, starts, per-90 efficiency metrics) with strict pre-transfer temporal alignment (including winter window protection).
3. **Phase 3 — Recency-Weighted Features & Dual-Track Evaluation**
   * Build recency-weighted 3-season aggregates (`t-1`, `t-2`, `t-3`), year-over-year trends, and league-strength adjustments.
   * Compare models **with** `market_val_amnt` (negotiation pricing) vs. **without** `market_val_amnt` (independent stat-driven scouting valuation).
4. **Phase 4 — Position-Specific MoE vs. Unified Architecture**
   * Group players into macro-positions (`GK`, `CB`, `Fullbacks`, `Midfielders`, `Forwards`) with position-relevant stats (e.g., Save % for GKs; duel/aerial % and progression for defenders; passing/defensive actions for midfielders; non-penalty goals/xG/shots for forwards).
   * Benchmark a single unified model, hard-split position sub-models, and a 2-stage residual MoE (global market context model + position-specific stat experts).
