# Nowcasting India's GDP growth with fast indicators

A pseudo-real-time test of whether monthly indicators, including digital and administrative data (UPI, GST, e-way bills), can estimate India's quarterly GDP growth before it is published, and how early in the quarter.

**Status:** a live nowcast for the October-December 2026 quarter is logged with timestamps in `results/live_nowcast_log.csv`. GDP for that quarter is expected around the end of February 2027, and the scored result will be added here.

## Headline findings

14 test quarters (June 2023 to September 2026), COVID quarters excluded from model training, each past quarter rebuilt using only data available at the time. *Refresh these numbers from `notebooks/06_final_results.ipynb` before publishing.*

- A core of four traditional indicators (IIP, Core-8, two PMIs) is **not clearly better** than a properly trained AR benchmark.
- Adding digital indicators (UPI, GST, e-way bills) lowers error by roughly 15-25% relative to the core, but the difference is **not statistically distinguishable from zero** after correcting for multiple comparisons. Physical, financial and agricultural indicators did not help.
- An equal-weight **average of a dynamic factor model and a bridge regression** had the lowest error, about 40-45% below AR. This rule was chosen after seeing results, so it is **exploratory**; the live quarters are its real test.
- Correlations between indicators and GDP growth are strong in volatile periods and **fade after 2022**.
- The live nowcast for October-December 2026 ranges from 7.5% to 10.0% depending on the method.

## Repository map

```
README.md
requirements.txt
src/
  helpers.py          growth rates, release-lag masking, RMSE, Diebold-Mariano test
  standardise.py      cleans messy source files into monthly series
  viirs_national.py   nightlights: state-month data to a national index
  nowcast.py          panel building, models (AR, bridge, PCA, DFM), backtest, block tests, live nowcast
  corrstudy.py        correlation study (lags, month of quarter, redundancy)
notebooks/
  02_panel_and_transforms.ipynb   build and audit the monthly panel
  04_blocks_and_live.ipynb        frozen plan, block tests, live nowcast log
  05_correlation_study.ipynb      descriptive correlation study
  06_final_results.ipynb          final model, final comparison, averaged results
results/
  preregistration.txt   the plan, frozen before the block tests, with dated addenda
  live_nowcast_log.csv  dated live nowcasts
  final_*.csv, block_tests_*.csv, corr_*.csv, figures/
docs/
  data_catalog.csv      series, sources, assumed release lags (to be verified)
  summary.pdf           two-page summary
  paper.pdf             full draft
```

## How to reproduce

1. Open a notebook from `notebooks/` in Google Colab.
2. Run once at the top: `!git clone https://github.com/[USER]/[REPO].git`, then `%cd [REPO]/notebooks`, then `import sys; sys.path.append("../src")`.
3. Provide your own data workbook (see below) and set `PATH` in the notebook's first cell.
4. Run the cells in order. Do not rerun the "freeze the plan" cell in notebook 04 once the plan is frozen.
5. rename each nowcast file to nowcast.py when running 

## Data

No raw data are included. Sources and assumed release lags are listed in `docs/data_catalog.csv`. Some series (for example PMIs) are licensed; check each provider's terms before redistributing. [Describe how someone can rebuild the workbook, or provide a small synthetic sample.]

## Method in brief

- **Pseudo-real-time design:** each indicator is hidden until its publication lag has passed, and only GDP quarters already published are used for estimation.
- **Models:** AR benchmark; equal-weight bridge regression; PCA; dynamic factor model (Kalman filter, EM estimation) feeding a bridge regression; equal-weight average of the factor model and the bridge.
- **Scoring:** RMSE and Diebold-Mariano tests with Holm and false-discovery corrections; block-by-block tests of added indicators.

## Pre-specified and exploratory

| Result | Status |
|---|---|
| Core, blocks, test window, COVID treatment, comparisons | Pre-specified (`results/preregistration.txt`) |
| Block tests | Pre-specified |
| Averaging rule, GST de-trending | Exploratory (adopted after seeing results) |
| Correlation study | Descriptive |

## Limitations

- Pseudo-real-time: latest-vintage GDP is used, not first releases.
- Small samples: 14-18 test quarters, so only large effects are detectable.
- Many comparisons were run on the same quarters; corrected p-values cover only the pre-specified family.
- Release lags are assumptions to be verified.
- IIP and GST feed GDP's construction, so part of their accuracy is accounting.

## Author and licence

[Name], [LinkedIn]. Code released under the MIT licence. Please cite this repository if you use it.
