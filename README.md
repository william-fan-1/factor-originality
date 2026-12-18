# factor-originality
An experiment designed at identifying original factors for asset pricing

## Project Structure
```text
factor-originality/
|-- data/
|   |-- factors/                  # cached factor returns
|   |-- logs/
|   |-- raw_data/
|   |   `-- <start>_<end>/        # per-ticker price and fundamentals Parquet caches
|   |-- sp500_universe/
|   `-- test_assets/
|-- modules/
|   |-- data_retrieval/
|   |   |-- benchmark.py
|   |   |-- fundamentals.py
|   |   |-- prices.py
|   |   |-- universe.py
|   |   `-- utils.py
|   |-- factors/
|   |   |-- factor.py             # Factor class: portfolio construction and caching
|   |   |-- mappings.py           # registry of every factor
|   |   |-- utils.py              # shared helpers
|   |   `-- <theme>.py            # one module per factor theme (e.g. value, momentum)
|   `-- redundancy/
|       |-- double_lasso.py
|       |-- heatmap.py
|       `-- pca.py
|-- notebooks/
|   |-- double_lasso.ipynb
|   |-- heatmap.ipynb
|   |-- pca.ipynb
|   `-- utils.py
|-- scripts/
|   |-- build_crsp_universe.py
|   `-- load_data.py
|-- .gitignore
`-- README.md
```

## Usage
The raw data and factor caches live in `data/`, which is not tracked by git, so you rebuild them yourself. Everything is pulled from [WRDS](https://wrds-www.wharton.upenn.edu/) (CRSP and Compustat), so you need a WRDS account with access to both. Install the dependencies in a virtual environment with `pip install -r requirements.txt`, then `pip install --no-deps wrds==3.5.0` (`wrds` declares an older pandas than this project uses, so it is installed separately). Put your login name in a `.env` file at the project root as `WRDS_USERNAME=<your username>` and run all commands below from the project root.

**1. Build the universe.** The universe is a point-in-time reconstruction of the S&P 500, not today's constituents. `build_crsp_universe.py` takes CRSP's historical index membership list (keyed by PERMNO, so ticker changes, share classes and reused tickers cannot mix companies) and keeps every security that was in the index at any point in the period, along with the dates it was a member.

```text
python scripts/build_crsp_universe.py --start 2004 --end 2024
```

`--start` and `--end` are years and cover January 1 of the start year through December 31 of the end year (defaults: 2004 and 2024). `--min-days` (default 5) drops securities that were in the index only briefly, such as one-day spin-off placeholders. Output goes to `data/sp500_universe/`.

**2. Download the data.** `load_data.py` reads that universe and pulls daily prices, volume and shares from CRSP (with the daily Fama-French factors attached), quarterly fundamentals from Compustat, and a market benchmark series, over the period plus some earlier history so rolling-window factors are valid from the first day. It writes one prices file and one fundamentals file per security, and one benchmark file, to `data/raw_data/<start>_<end>/`.

```text
python scripts/load_data.py 2004 2024
```

The two years must match the ones used to build the universe (optionally pass `--universe <csv>` to use a different universe file, and `--chunk-size` to change how many securities are requested from WRDS at a time, default 50). Securities that are already cached are skipped, so an interrupted run can be restarted, and any securities that fail are listed in `data/logs/`. Delete a security's files to force a refresh.

**3. Run the notebooks.** The notebooks in `notebooks/` load the cached data, align fundamentals to the first trading day on which they were publicly available, and flag each stock's index membership on every date, so a stock is ranked only while it was actually in the index. They then build every registered factor and run the redundancy analysis (`heatmap.ipynb`, `pca.ipynb` and `double_lasso.ipynb`). Set `START_YEAR` and `END_YEAR` at the top of a notebook to the period you downloaded. Factor returns are cached in `data/factors/`, so the first run is slow and later runs are fast.

## Factor construction

### Themes

Factors follow the 13 themes of Jensen, Kelly, and Pedersen (2023) (their Table 9), with one module per theme in `modules/factors/`. Each factor is a signal function that takes the point-in-time daily panel and adds one signal column. Every factor is registered in `modules/factors/mappings.py` with its signal column and its direction (whether the long leg is the high or low tercile of the signal, following the sign in JKP). `Factor` in `modules/factors/factor.py` turns any registered signal into a long-short return series. Shared logic lives in `modules/factors/utils.py`.

| Theme | Implemented | Omitted |
|---|---|---|
| Accruals | 5 | 0 |
| Debt Issuance | 6 | 1 |
| Investment | 19 | 4 |
| Low Leverage | 9 | 2 |
| Low Risk | 14 | 4 |
| Momentum | 7 | 2 |
| Profit Growth | 11 | 1 |
| Profitability | 10 | 1 |
| Quality | 16 | 3 |
| Seasonality | 7 | 5 |
| Short-Term Reversal | 5 | 1 |
| Size | 5 | 0 |
| Value | 17 | 2 |
| **Total** | **131** | **26** |

### Omitted factors

Factors are left out, rather than approximated, when the JKP documentation is ambiguous or the data cannot support them faithfully. Fields that WRDS can supply are added to the data pull instead of omitting the factor.

| Theme | Factor | Reason | Rationale |
|---|---|---|---|
| Debt Issuance | `ni_ar1` | Ambiguous spec | Autocovariance of ROA, but no estimation window, minimum observations or sampling frequency is given. |
| Investment | `emp_gr1` | Missing data | Needs employees, an annual-only Compustat item; this repo is quarterly and the point-in-time alignment of annual data is undecided. |
| Investment | `lnoa_gr1a` | Ambiguous spec | The PDF is inconsistent: the name says "scaled by average assets" but the formula divides by the change in assets, which can be near zero. |
| Investment | `mispricing_mgmt` | Missing dependency | Stambaugh-Yuan composite of rank-averaged anomalies; several inputs and the rank construction are not built. |
| Investment | `seas_2_5na` | Ambiguous spec | "Non-annual lags from year t-2 to t-5" does not say which monthly lags are included. |
| Low Leverage | `age` | Data semantics | Firm age needs each firm's first CRSP/Compustat observation; the price cache starts in 2004, so age would be capped and wrong for older firms. |
| Low Leverage | `ni_ivol` | Ambiguous spec | Rolling regression "split into n groups" with no window length, group count or frequency. |
| Low Risk | `beta_dimson_21d` | Ambiguous spec | "As described in Dimson (1979)": no number of market leads and lags, and no rule for combining the coefficients. |
| Low Risk | `earnings_variability` | Ambiguous spec | A 60-month standard deviation with no sampling frequency (annual vs. quarterly) or minimum observations. |
| Low Risk | `ivol_hxz4_21d` | Missing dependency | Needs the Hou-Xue-Zhang q-factor returns, which are not on WRDS. |
| Low Risk | `seas_6_10na` | Ambiguous spec | Same lag-set ambiguity as `seas_2_5na`. |
| Momentum | `resff3_6_1`, `resff3_12_1` | Ambiguous spec | Residual momentum from Fama-French 3-factor residuals, but no regression frequency, window or exact scaling is given. |
| Profit Growth | `sale_emp_gr1` | Missing data | Needs annual employees (same blocker as `emp_gr1`). |
| Profitability | `o_score` | Ambiguous spec | Ohlson O-score: the PDF's size term `o_lat = AT*_{t-1}` looks like a typo for `log(AT)`, and the corrected-score changelog gives no detail. Skipped by choice. |
| Quality | `mispricing_perf` | Missing dependency | Stambaugh-Yuan composite that ranks `o_score`. |
| Quality | `qmj_safety` | Missing dependency | Averages in `o_score`, which is not implemented. |
| Quality | `qmj` | Missing dependency | Composite that includes `qmj_safety`. |
| Seasonality | `kz_index` | Ambiguous spec | A "number of observations <= 12" rule that does not say what is counted and conflicts with the missing-lag rule. |
| Seasonality | `lti_gr1a` | Data semantics | Needs investment and advances; the quarterly item is populated for only about 5% of firm-quarters (the annual item would need alignment). |
| Seasonality | `seas_11_15an` | Insufficient history | A 15-year lookback against about 20 years of cached prices leaves too few valid years. |
| Seasonality | `seas_11_15na` | Ambiguous spec | Unspecified lag set, plus the same history problem as `seas_11_15an`. |
| Seasonality | `seas_16_20an` | Insufficient history | A 20-year lookback leaves under four years of signals. |
| Short-Term Reversal | `iskew_hxz4_21d` | Missing dependency | Needs the Hou-Xue-Zhang q-factor returns. |
| Value | `eq_dur` | Ambiguous spec | Equity duration is defined with constants (`horizon`, `r`, `roe_mean`, `roe_ar1`, `g_mean`, `g_ar1`) whose values are never stated. |
| Value | `ival_me` | Missing dependency | Frankel-Lee intrinsic value needs analyst earnings forecasts. Scrapped by choice. |

### Coverage

Coverage is the share of S&P 500 member-days, from the start of 2004 through 2024, on which a factor has a valid signal. Low coverage usually reflects structural gaps (for example only a minority of firms report R&D) or strict validity rules (such as positive denominators), plus the burn-in of long lookback windows. The table is sorted from highest to lowest coverage. "Avg stocks" is the average number of members with a valid signal per day (about 476 members are in the index on an average day).

<details>
<summary>Coverage for all factors</summary>

| Factor | Theme | Coverage | Avg stocks |
|---|---|---|---|
| `market_equity` | Size | 100.0% | 476 |
| `prc` | Size | 100.0% | 476 |
| `coskew_21d` | Seasonality | 99.9% | 476 |
| `bidaskhl_21d` | Low Leverage | 99.9% | 476 |
| `rmax5_21d` | Low Risk | 99.9% | 476 |
| `iskew_capm_21d` | Short-Term Reversal | 99.9% | 476 |
| `iskew_ff3_21d` | Short-Term Reversal | 99.9% | 476 |
| `ivol_capm_21d` | Low Risk | 99.9% | 476 |
| `ivol_ff3_21d` | Low Risk | 99.9% | 476 |
| `rmax1_21d` | Low Risk | 99.9% | 476 |
| `rskew_21d` | Short-Term Reversal | 99.9% | 476 |
| `rvol_21d` | Low Risk | 99.9% | 476 |
| `st_rev` | Short-Term Reversal | 99.9% | 476 |
| `zero_trades_21d` | Low Risk | 99.9% | 476 |
| `asst_me` | Value | 99.8% | 475 |
| `be_me` | Value | 99.8% | 475 |
| `cash_at` | Low Leverage | 99.8% | 475 |
| `mom_3_1` | Momentum | 99.8% | 476 |
| `mom_6_1` | Momentum | 99.7% | 475 |
| `mom_6_0` | Momentum | 99.7% | 475 |
| `ami_126d` | Size | 99.6% | 474 |
| `ni_inc` | Quality | 99.6% | 474 |
| `dolvol_126d` | Size | 99.6% | 474 |
| `dolvol_var_126d` | Profitability | 99.6% | 474 |
| `ni_assts_q` | Quality | 99.6% | 474 |
| `niq_be` | Profitability | 99.6% | 474 |
| `sale_grwth_q` | Investment | 99.6% | 474 |
| `turnover_126d` | Low Risk | 99.6% | 474 |
| `turnover_var_126d` | Profitability | 99.6% | 474 |
| `zero_trades_126d` | Low Risk | 99.6% | 474 |
| `mom_9_1` | Momentum | 99.5% | 474 |
| `seas_11_1na` | Momentum | 99.4% | 473 |
| `ne_payout` | Value | 99.4% | 473 |
| `nsi_12m` | Value | 99.4% | 473 |
| `prc_high_252` | Momentum | 99.4% | 473 |
| `mom_12_1` | Momentum | 99.4% | 473 |
| `ret_12_7` | Profit Growth | 99.4% | 473 |
| `seas_1_1an` | Profit Growth | 99.3% | 473 |
| `bev_mev` | Value | 99.3% | 473 |
| `betadown_252d` | Low Risk | 99.3% | 473 |
| `rmax5_rvol_21d` | Short-Term Reversal | 99.3% | 473 |
| `ivol_capm_252d` | Low Risk | 99.3% | 473 |
| `netdebt_me` | Low Leverage | 99.3% | 473 |
| `zero_trades_252d` | Low Risk | 99.3% | 473 |
| `asst_grwth` | Investment | 99.2% | 472 |
| `cap_to` | Quality | 99.2% | 472 |
| `e_pe` | Value | 99.2% | 472 |
| `roe` | Profitability | 99.2% | 472 |
| `sale_me` | Value | 99.2% | 472 |
| `be_gr1_a` | Investment | 99.1% | 472 |
| `dbnetis_at` | Seasonality | 99.1% | 472 |
| `pi_nix` | Seasonality | 99.1% | 472 |
| `taccrls_assts` | Accruals | 99.1% | 472 |
| `taccrls_pct` | Accruals | 99.0% | 471 |
| `niq_at_chg1` | Profit Growth | 98.9% | 471 |
| `niq_be_chg1` | Profit Growth | 98.9% | 471 |
| `ocf_me` | Value | 98.7% | 470 |
| `ocf_assts` | Profitability | 98.7% | 470 |
| `fnl_gr1_a` | Debt Issuance | 98.6% | 470 |
| `nfna_gr1_a` | Debt Issuance | 98.6% | 470 |
| `gp_sales` | Quality | 98.5% | 469 |
| `gp_assts` | Quality | 98.5% | 469 |
| `op_accrls_pct` | Accruals | 98.5% | 469 |
| `op_accrl_assts` | Accruals | 98.5% | 469 |
| `sale_grwth` | Investment | 98.4% | 469 |
| `fcf_me` | Value | 98.3% | 468 |
| `gp_assts_l1` | Quality | 98.3% | 468 |
| `div12m_me` | Value | 98.1% | 467 |
| `tax_gr1a` | Profit Growth | 98.1% | 467 |
| `nei_assts` | Value | 97.9% | 466 |
| `qmj_prof` | Quality | 97.8% | 466 |
| `ocf_at_chg1` | Profit Growth | 97.6% | 465 |
| `op_be` | Quality | 97.6% | 465 |
| `ebit_sales` | Profitability | 97.6% | 465 |
| `ebit_bev` | Profitability | 97.6% | 465 |
| `capex_gr1_a` | Investment | 97.1% | 462 |
| `dgp_dsale` | Quality | 96.9% | 462 |
| `at_be` | Low Leverage | 96.6% | 460 |
| `inv_gr1_a` | Investment | 95.8% | 456 |
| `be_mev` | Value | 93.4% | 445 |
| `debt_me` | Value | 93.4% | 445 |
| `niq_su` | Profit Growth | 93.4% | 445 |
| `saleq_su` | Profit Growth | 93.4% | 445 |
| `assts_to` | Quality | 92.9% | 442 |
| `dsale_drec` | Profit Growth | 92.0% | 438 |
| `noa_gr1_a` | Investment | 91.6% | 436 |
| `eqpo_me` | Value | 91.5% | 436 |
| `capex_gr1` | Investment | 91.4% | 435 |
| `sale_gr3` | Investment | 89.6% | 427 |
| `debt_gr3` | Debt Issuance | 89.3% | 425 |
| `capex_gr2` | Investment | 87.9% | 418 |
| `ocfq_saleq_std` | Low Risk | 87.6% | 417 |
| `ret_60_12` | Investment | 87.5% | 416 |
| `opex_assts` | Quality | 87.5% | 417 |
| `op_assts` | Quality | 87.5% | 417 |
| `op_assts_l1` | Quality | 87.5% | 417 |
| `cbop_assts` | Quality | 87.2% | 415 |
| `cbop_assts_l1` | Quality | 87.2% | 415 |
| `seas_2_5an` | Seasonality | 87.0% | 414 |
| `beta_60m` | Low Risk | 87.0% | 414 |
| `betabab_1260d` | Low Risk | 86.9% | 414 |
| `corr_1260d` | Seasonality | 86.9% | 414 |
| `npayout_yld` | Value | 86.2% | 410 |
| `ebitda_mev` | Value | 84.5% | 402 |
| `capex_gr3` | Investment | 82.7% | 394 |
| `capex_abn` | Debt Issuance | 82.0% | 391 |
| `noa_assts` | Debt Issuance | 82.0% | 390 |
| `coa_gr1_a` | Investment | 81.9% | 390 |
| `aliq_assts` | Investment | 81.9% | 390 |
| `aliq_mat` | Low Leverage | 81.9% | 390 |
| `ncoa_gr1_a` | Investment | 81.9% | 390 |
| `ncol_gr1_a` | Debt Issuance | 81.2% | 387 |
| `nncoa_gr1_a` | Investment | 81.1% | 386 |
| `col_gr1_a` | Investment | 79.5% | 378 |
| `cowc_grwth` | Accruals | 79.4% | 378 |
| `ope_be` | Profitability | 79.2% | 377 |
| `ope_bel1` | Profitability | 79.2% | 377 |
| `nti_assts` | Value | 79.0% | 376 |
| `f_score` | Profitability | 79.0% | 376 |
| `z_score` | Low Leverage | 77.8% | 371 |
| `qmj_growth` | Quality | 76.9% | 366 |
| `inv_gr1` | Investment | 76.4% | 364 |
| `dsale_dsga` | Profit Growth | 74.8% | 356 |
| `dsale_dinv` | Profit Growth | 73.1% | 348 |
| `sti_gr1a` | Seasonality | 72.4% | 345 |
| `tangibility` | Low Leverage | 62.6% | 298 |
| `ppeinv_gr1_a` | Investment | 61.5% | 293 |
| `seas_6_10an` | Seasonality | 60.8% | 290 |
| `rd_sale` | Low Leverage | 39.4% | 188 |
| `rd_me` | Size | 39.4% | 188 |
| `rd5_at` | Low Leverage | 32.2% | 153 |

</details>

### Method

Factors were constructed using canonical definitions and in cases of fundamental data where a specific field may not have been queried or retrieved, metrics were recreated using accounting identities to create factors. In the case of "fundamental" factors, if they used a flow variable, such as `net_income`, the 4 most recent quarters would be summed, while stock variables, such as `cash_and_equivalents` were used as is on the balance sheet.

When constructing factors that used fundamental data, I had 2 considerations:
1. I had to align the filing date with the trading date as opposed to simply the "`as_of`" since the market didn't know about the data until the filing was released.
2. For filings that were released after 4 PM ET, I had to align them to the following trading day since traders were unable to "act" on the information until the following day.

In accordance with the procedure followed by Jensen, Kelly, and Pedersen, when constructing factors, I performed the following steps:
- Rank stocks in my universe by factor value
- Construct portfolios of terciles, long the top tercile and short the bottom tercile
- Compute capped-weighted return
- Weight stocks by market cap, winsorizing at 80th percentile to ensure mega-caps do not dominate
- The factor return is then defined as the high-tercile return minus the low-tercile return, corresponding to the excess return of a long-short zero-net-investment strategy. 


## Originality
The project asks how much of the factor zoo is original: how many independent sources of variation the published factors really contain, and how many carry pricing information the others do not already capture. To answer that, I rebuilt the factors from raw data (the construction above) and ran redundancy analyses on their returns.

**Implementation.** 131 of the factors in Jensen, Kelly, and Pedersen (2023) are rebuilt on a point-in-time S&P 500 universe. Each one becomes a daily long-short return series from the tercile procedure described above, and the daily returns are compounded into monthly returns for the redundancy tests.

**Principal component analysis (main result).** `pca.ipynb` runs PCA on the monthly returns of all the factors, in four steps. The code is in `modules/redundancy/pca.py`.
1. *How many components.* Returns are standardized, and parallel analysis chooses the number of components. A component is kept only if its eigenvalue beats the 95th percentile of the matching eigenvalue from 1,000 permuted copies of the data in which the factors are independent. A small number of components relative to 131 factors means most of the zoo is repackaging the same few sources of variation.
2. *What the components are.* The loadings show which factors move together on each component, and squared loadings summed by theme show how much of each component comes from each theme. A component dominated by one theme means that theme's factors are largely redundant with each other. A component spread across themes captures something the themes share.
3. *How redundant each factor is.* Each factor is left out in turn: PCA is fit on the other 130 factors only, and the left-out factor's monthly return is regressed on those components' scores. Leaving the factor out matters, because the components of a full-sample PCA are built partly from the factor itself, so its in-sample R-squared and loadings are partly mechanical. The R-squared is the share of the factor's variance that the other factors' components explain, and a low value means the factor has a lot of variation they cannot reproduce. A factor is called *redundant* if the components jointly explain a statistically detectable share of it, which is tested with the F-test that all the regression slopes are zero. The p-values are adjusted across the 131 factors with Benjamini-Hochberg at a 5% false discovery rate, and 129 of the 131 factors are flagged as redundant. The F-test assumes normal errors and fixed regressors, and here the components are estimated and returns have fat tails and serial dependence, so I check it with a circular-shift test. The factor's return series is rotated by every shift from 1 to T-1 months against the fixed component scores, which breaks the alignment with the components while keeping the factor's own serial dependence, and the shift p-value is the share of rotations that explain at least as much as the real data. The shift test confirms 128 of the 129 factors the F-test flags, so the F-test's result is not an artifact of its distributional assumptions.
4. *Ranking.* Factors are also ranked by leave-one-out R-squared, from lowest to highest. A statistical test says whether any overlap is detectable, and the R-squared says how much there is, so the ranking separates factors that are only just flagged from those that are mostly explained. A factor that is not flagged as redundant is not shown to be original, because the test can lose power in a sample of this length. The claim that a factor is original rests on a second criterion, the double-selection test below.

**Correlation heatmaps.** `heatmap.ipynb` shows how strongly factors move together, within and across themes. It gives a pairwise view of the same overlap.

**Taming the Factor Zoo (robustness check).** For robustness, I recreated the methodology of Feng, Giglio, and Xiu (2020) and pointed it at the same factor returns used in the PCA (`double_lasso.ipynb`, with the implementation in `modules/redundancy/double_lasso.py`). Their double-selection test asks, for each factor, whether it adds pricing information beyond all the others. A LASSO picks the other factors that matter for pricing a set of test assets (here, the 25 Fama-French size and book-to-market portfolios). The test then estimates the factor's stochastic discount factor (SDF) loading, with Newey-West standard errors, given those controls. A loading that is statistically zero means the other factors already price whatever that factor prices, so it is redundant.

**Redundancy versus originality.** The two methods answer different questions, and the difference is the point of using both.
- *PCA measures overlap in variation.* A factor is redundant if its monthly returns move with a combination of the other factors' components, so it rises and falls in the same months as the rest of the zoo. This says nothing about whether the factor earns a premium. It describes the covariance structure, and the factor's average return plays no part in the test.
- *The double-selection test measures originality in pricing.* A factor is original if it has a nonzero SDF loading after controlling for the other factors. It adds information about the cross-section of test-asset returns that the others do not already carry. This is the question Feng, Giglio, and Xiu (2020) ask, and it is about expected returns, not about comovement.

The two can disagree. A factor can share variation with others and still be priced separately. A factor can also be orthogonal to the others and unpriced, because it is noise. So a low overlap in the PCA is necessary for a factor to be original in variation, but it is not sufficient for the factor to be priced. I treat a factor as original only if it passes both: it is not flagged as redundant in the leave-one-out test, and its SDF loading in the double-selection test is significant.

Two factors pass both tests: coskewness (`coskew_21d`) and annual seasonality year one (`seas_1_1an`). The F-test flags 129 of the 131 factors as redundant, and the circular-shift test confirms 128 of those 129. The double-selection test is used on the same 168 months of factor returns as the PCA, so the two comparisons are made on identical data. It differs from the paper's own results: its sample is much smaller (25 test assets, not 200+; 168 months from 2011 to 2024 in which every factor has a return), and the notebook uses 20 cross-validation seeds, not 200. Individual factor results are therefore noisier than the paper's, and a factor that fails to pass may be a power problem as much as a redundancy finding.

**References.**
- Feng, G., Giglio, S., and Xiu, D. (2020). Taming the Factor Zoo: A Test of New Factors. *The Journal of Finance*, 75(3), 1327-1370.
- Jensen, T. I., Kelly, B., and Pedersen, L. H. (2023). Is There a Replication Crisis in Finance? *The Journal of Finance*, 78(5), 2465-2518.
