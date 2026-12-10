# County Heart Health Explorer

A reproducible Streamlit data product for county public health analysts to investigate age-adjusted coronary heart disease (CHD) prevalence, compare geographically validated regression models, and explore similar county health profiles. This extends the midterm heart-disease dashboard to a continuous outcome and a documented public dataset.

![Model validation from the student's local run](evidence/08_model_metrics.png)

## Key findings from the documented local run

- 2,956 counties/county equivalents in 49 state/DC groups; all selected measures are from 2023.
- State-grouped holdout: 2,474 training counties, 482 test counties across 10 unseen states.
- Ridge regression: held-out MAE 0.1911 percentage points, R² 0.9248, approximately 73.1% lower MAE than the mean baseline. Ordinary linear regression performed almost identically.
- Smoking has the strongest marginal CHD correlation (r = 0.921) and highest held-out permutation importance.
- PCA retains 88.83% of standardized predictor variance in two components. Exploratory K-means selects k=2; mean CHD is 5.50% versus 6.75% across clusters.

These findings are transcribed from the student's local run; see [execution evidence](evidence/README.md) and [final report](FINAL_REPORT.md). They are same-year county-level associations between CDC model-based estimates, not causal effects or individual clinical predictions.

## Quick start

Python 3.10–3.12 recommended. From the repository root:

```bash
python -m pip install -r requirements.txt
python download_data.py
python -m streamlit run app.py
```

If you already have `data/places_2025.csv`, skip the download and use your original snapshot. The downloader retrieves the selected age-adjusted measures from the CDC 2025 release. The saved snapshot supports offline analysis. If downloading fails, export the official county CSV manually and save it at that path. The app also accepts an uploaded official long-format or GIS-friendly CSV.

## Reproduce the analysis

```bash
python analysis.py
python -m jupyter nbconvert --to notebook --execute --inplace analysis.ipynb --ExecutePreprocessor.timeout=900
```

Or open `python -m notebook analysis.ipynb`, restart the kernel and run all cells, then save. Results are exported to `outputs/` by either analysis workflow.

For submission preparation with an existing CSV and actual retrieval date:

```bash
python prepare_submission.py --retrieved YYYY-MM-DD
```

Replace the date with the real acquisition date. This helper runs and saves the notebook, exports results through the notebook, records the file hash and actual Python package versions. If the acquisition date is unknown, omit the flag; it will be recorded as unknown. Review the generated output, report and disclosure yourself before publication.

## Data and observation unit

Source: [CDC PLACES County Data, 2025 release](https://data.cdc.gov/d/swc5-untb). API: `https://data.cdc.gov/resource/swc5-untb.csv`. [GIS-friendly release](https://data.cdc.gov/d/i46a-9kgh). [CDC methodology](https://www.cdc.gov/places/methodology/index.html). One row after preparation is a county or county equivalent, keyed by five-digit FIPS; all variables are age-adjusted prevalence percentages.

| Measure ID | Variable | Role |
|---|---|---|
| CHD | Coronary heart disease | Outcome |
| OBESITY | Obesity | Predictor |
| CSMOKING | Current smoking | Predictor |
| DIABETES | Diagnosed diabetes | Predictor |
| BPHIGH | High blood pressure | Predictor |
| LPA | Physical inactivity | Predictor |

## Analytical workflow

1. Audit missingness, duplicates, identifiers and out-of-range values. Reshape long data; drop missing outcomes. Fit predictor imputation and scaling inside training folds.
2. Explore CHD distribution, county scatterplots, state boxplots and Pearson correlations.
3. Compare mean baseline, ordinary linear regression, ridge and random forest using grouped training CV; evaluate on whole unseen states. Inspect residuals, worst errors, state MAE, and held-out permutation importance.
4. Standardize the five predictors for exploratory PCA and K-means. Select k by silhouette from 2–6; describe CHD after forming clusters.
5. Compare county profiles and CDC uncertainty intervals through the app; filters affect descriptive views, not national model training.

## Repository structure

| Path | Purpose |
|---|---|
| `app.py` | Streamlit dashboard |
| `analysis.py` | Shared analysis, corrected identifier cleaning, model training and export |
| `analysis.ipynb` | Reproducible analysis notebook |
| `download_data.py` | Official data retrieval |
| `prepare_submission.py` | Local notebook execution, provenance and environment capture |
| `data/` | Official data snapshot and provenance (copy from local run or download) |
| `outputs/` | Exact machine-generated results after running notebook |
| `evidence/` | Student-provided screenshots and transcribed metrics |
| `FINAL_REPORT.md` | English report based on the documented run |
| `AI_DISCLOSURE.md` | AI assistance, actual prompts, student verification and contribution fields |
| `test_analysis.py` | Synthetic smoke tests (not research data) |
| `archive/` | Optional historical midterm repair |

## Limitations

CDC estimates may share statistical inputs; high R² does not show individual risk, causality or future-year prediction. County averages are unweighted. Geographic dependence, omitted variables and CDC estimation uncertainty may affect results. Clusters are descriptive, not clinically validated risk categories.

## Before submission

The packaged source matches the corrected analysis used in the documented local run. The official CSV and executed notebook are not supplied in this archive; copy the local CSV and execute the notebook. Record data provenance, compare the outputs to the documented run, finish the personal contribution and verification sections of the disclosure, and fill the author/course/date and repository URL in the report. Follow course AI-use policies. See [submission checklist](SUBMISSION_CHECKLIST.md) and [test notes](TEST_NOTES.md).
