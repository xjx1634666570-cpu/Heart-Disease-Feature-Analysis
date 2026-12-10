# County Heart Health Explorer
## County-Level Coronary Heart Disease Prevalence Analysis

**Author:** Jinxiang [complete name]  
**Course:** [confirm course]  
**Date:** [submission date]

### Abstract
This project extends a midterm individual-level heart disease classification dashboard into a county-level public health data product. Using the CDC PLACES 2025 release, the analysis examines five age-adjusted health indicators associated with coronary heart disease (CHD) prevalence across 2,956 counties and county equivalents. Ridge regression selected through state-grouped cross-validation achieved a held-out MAE of 0.1911 percentage points and R² of 0.9248. Smoking had the strongest marginal correlation with CHD (r = 0.921) and the highest held-out permutation importance. PCA and exploratory K-means identified two contrasting health profiles. The Streamlit application supports county comparisons, data quality review, and model evaluation. Findings concern same-year county-level modeled estimates, not individual disease risk or causal effects.

### 1. Problem, audience, and research questions
The product is intended for local public health departments and health analysts who need to compare county health burdens and identify counties that differ from broader patterns. The project asks which indicators are most associated with CHD prevalence, whether regression improves on a constant baseline in unseen states, and whether counties can be grouped into useful descriptive health profiles. The midterm's weak correlations and unvalidated classification feature importance motivated the change to a continuous outcome, a documented public dataset, and a geographic validation design.

### 2. Dataset and preparation
The source is CDC PLACES County Data, 2025 release [1]. All six selected measures use 2023 data and age-adjusted prevalence percentages among adults. The observation unit is a county or county equivalent, identified by FIPS. The outcome is CHD prevalence; predictors are obesity, current smoking, diabetes, high blood pressure and physical inactivity. The selected data were retrieved via the CDC Socrata API and reshaped from long format into one row per county. CDC estimates use multilevel regression and poststratification, rather than direct measurements of every county resident [2].

| Data quality item | Count |
|---|---:|
| Raw selected measure rows | 17,748 |
| Exact duplicate rows | 0 |
| Rows excluded for missing county identifiers | 6 |
| Non-county or invalid identifier rows excluded | 0 |
| Counties before outcome cleaning | 2,957 |
| Missing values before outcome cleaning, per indicator | 1 |
| Invalid prevalence values, per indicator | 0 |
| Counties excluded for missing CHD | 1 |
| Final counties | 2,956 |
| State/DC groups represented | 49 |

Prevalence values are constrained to 0–100. Missing predictor values are handled using median imputation fitted within training folds; scaling is also fitted within training folds for linear and ridge regression. Exploratory clustering uses a separate full-data imputation and scaling workflow. Counties are equally weighted, so county averages are not population prevalence estimates. The optional historical app in `archive/legacy_app.py` repairs the midterm alcohol parsing problem by preserving the literal category None and one-hot encoding the alcohol categories.

### 3. Exploratory data analysis
The CHD histogram is concentrated roughly between 5% and 7% with a right tail. State-level box plots reveal geographic heterogeneity. The obesity scatterplot shows a positive relationship with CHD (r = 0.701, n = 2,956).

| Predictor | Pearson correlation with CHD |
|---|---:|
| Smoking | 0.921 |
| Physical inactivity | 0.850 |
| Diabetes | 0.825 |
| High blood pressure | 0.791 |
| Obesity | 0.701 |

All five correlations are positive. Predictors also correlate strongly with one another: diabetes and high blood pressure have r = 0.876, while diabetes and physical inactivity have r = 0.873. This motivates ridge regularization and caution when interpreting individual coefficients. Correlation does not establish causality.

### 4. Methods and validation
A mean baseline, multiple linear regression, ridge regression and random forest regression were compared. Entire states were separated using GroupShuffleSplit with seed 42. Training comprised 2,474 counties in 39 state/DC groups; holdout comprised 482 counties in 10 states (ID, LA, MD, MT, NC, ND, NM, VT, WA, WV). Five-fold GroupKFold within training states was used for selection and tuning by MAE. The selected ridge alpha was 10; the selected forest maximum depth was 8 and minimum leaf size 5. The test set was not used for tuning. Training CV scores for tuned models are selection estimates rather than unbiased estimates. MAE and RMSE are measured in percentage points (pp); R² measures explained variation relative to a constant test-mean benchmark.

PCA was performed on five standardized predictors. K-means used all five standardized predictors rather than the two plotted principal components. The outcome was excluded from clustering. Candidate k values 2–6 were compared using silhouette scores (sample of up to 2,000 counties). Held-out permutation importance was calculated using 15 repetitions with negative MAE scoring.

### 5. Regression results
| Model | Training CV MAE (pp) | Test MAE (pp) | Test RMSE (pp) | Test R² |
|---|---:|---:|---:|---:|
| Mean baseline | 0.6351 | 0.7096 | 0.9023 | -0.0062 |
| Linear regression | 0.1814 | 0.1912 | 0.2464 | 0.9250 |
| Ridge regression | 0.1812 | 0.1911 | 0.2467 | 0.9248 |
| Random forest | 0.1998 | 0.2185 | 0.2729 | 0.9080 |

Ridge regression was selected by the lowest training CV MAE. Its held-out MAE was 0.5185 pp lower than the baseline, a reduction of approximately 73.1%. Ordinary linear regression achieved virtually identical performance and slightly lower RMSE. The evidence does not establish a meaningful performance advantage for ridge over ordinary linear regression. Random forest did not improve on either linear approach in this split. R² is not classification accuracy.

Smoking ranked highest in held-out permutation importance (approximately 0.49 pp MAE increase based on the displayed chart), followed by diabetes (approximately 0.15 pp). These estimates should be replaced with exact exported values if additional precision is needed. Permutation repeat standard deviations are not confidence intervals, and correlated predictors can share predictive information.

| Predictor | Ordinary linear regression coefficient (CHD pp per 1 training SD) |
|---|---:|
| Obesity | -0.0756 |
| Smoking | 0.5441 |
| Diabetes | 0.2511 |
| High blood pressure | -0.0080 |
| Physical inactivity | 0.1266 |

These coefficients are from ordinary linear regression, not the selected ridge model. The negative conditional coefficients for obesity and high blood pressure despite positive marginal correlations illustrate why adjustment and collinearity complicate interpretation. They do not show protective medical effects.

### 6. Failure cases and geographic variation
Butte County, Idaho, had the largest displayed holdout absolute error: CDC CHD estimate 7.1%, predicted 6.262%, residual +0.838 pp. Madison County, Idaho, and Luna County, New Mexico, also had large positive residuals (0.8342 and 0.7798 pp respectively). New Mexico and Idaho had state MAEs of 0.373 and 0.371 pp, while Louisiana had MAE 0.099 pp. The positive mean residuals in Idaho, New Mexico and Washington indicate underprediction in these held-out regions. Geographic and socioeconomic differences are possible explanations, not tested conclusions. Residual plots and geographic error tables are provided by the application. Additional repeated geographic splits would help evaluate the stability of these observations.

### 7. PCA and county profiles
PC1 explained 80.92% and PC2 explained 7.92% of standardized predictor variance (88.83% combined, calculated before rounding). PC1 weights were positive and similar across all five indicators (0.427–0.465), suggesting a shared health-burden dimension. The highest displayed silhouette score was approximately 0.43 for k = 2, suggesting a useful but imperfect descriptive division, not two medically validated classes.

| Indicator | Cluster 1 | Cluster 2 |
|---|---:|---:|
| Counties | 1,831 | 1,125 |
| CHD (%) | 5.50 | 6.75 |
| Obesity (%) | 35.43 | 41.21 |
| Smoking (%) | 14.47 | 19.39 |
| Diabetes (%) | 9.80 | 13.39 |
| High blood pressure (%) | 30.76 | 38.06 |
| Physical inactivity (%) | 23.86 | 32.16 |

Cluster 2 had higher means for all five predictors and CHD prevalence about 1.25 pp higher than Cluster 1. Since CHD was not used for clustering, this comparison supplies a descriptive outcome contrast. It is not an independent validation sample, and the visible overlap between profiles indicates a continuum of health burden rather than a strict clinical boundary.

### 8. Streamlit product and use case
The app includes data quality, EDA and county comparison, geographic model validation, risk profiles, and county lookup. For example, Autauga County, Alabama, has an age-adjusted CHD estimate of 5.60% (CDC 95% interval 4.9–6.4%). Its high blood pressure prevalence is 38.2% versus the all-county median of 32.8%, a difference of 5.4 pp. This comparison can guide further investigation, not prove the cause of the county's disease burden. The CDC interval is not a regression prediction interval. State filters change descriptive views; model training and validation use the complete analysis dataset. Data, held-out predictions and cluster assignments can be exported.

### 9. Limitations and conclusion
All six measures are model-based, same-year county estimates and may share estimation inputs. High predictive performance can partly reflect shared modeling structure and geographic correlation, rather than independent clinical prediction. State holdout helps evaluate geographic generalization but does not establish future-year performance. County-level findings cannot be transferred to individual risk; omitted socioeconomic factors, healthcare access, measurement uncertainty and geographic dependence remain. Equal county weighting limits national population interpretation. Clustering depends on chosen variables and scaling; its silhouette criterion does not establish clinical categories. The project does not provide calibrated predictive uncertainty for the regression model.

Overall, regression substantially improved on the mean baseline, smoking was the strongest marginal and held-out predictive indicator, and the clustering exposed a contrasting county health profile. The app enables public health analysts to investigate these patterns and inspect geographic failure cases. The results support exploratory comparison rather than causal or diagnostic decisions.

### Selected execution figures

Student-provided screenshots from the documented local run (not independently regenerated):

![Correlation matrix](evidence/06_correlations.png)

![Held-out regression validation](evidence/09_prediction_residuals.png)

![PCA visualization](evidence/13_pca_scatter.png)

See [all execution screenshots](evidence/README.md).

### References
1. CDC. PLACES: Local Data for Better Health, County Data, 2025 release. https://data.cdc.gov/d/swc5-untb
2. CDC. PLACES methodology. https://www.cdc.gov/places/methodology/index.html
3. CDC. PLACES measure definitions. https://www.cdc.gov/places/
4. Scikit-learn documentation. https://scikit-learn.org/stable/

### Reproducibility and AI disclosure — complete before submission
Run and save all cells in `analysis.ipynb`, include the corrected `analysis.py`, original downloaded CSV or documented reproducible retrieval, exact environment dependencies, and outputs. Record the retrieval date and file SHA-256 from the actual local file. Insert the final GitHub URL. Complete `AI_DISCLOSURE.md` with actual prompts, verification and independent contributions, following course rules. ChatGPT (GPT-6.2) assisted substantially with the design, implementation, debugging and report; do not claim independent authorship of those portions. The student has demonstrated execution of the Python analysis and Streamlit app through supplied screenshots. Notebook execution, repository publication and independent analytical contributions have not yet been verified. This draft uses the student's screenshots and project code; the underlying CDC CSV and exact output tables were not independently rerun in the report-writing environment. Replace approximate chart readings with exact exported values if needed and add selected figures from the actual app or notebook.
