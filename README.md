# Manufacturing Quality Screening

A Databricks-compatible experiment using **1,567 real semiconductor production records** from the UCI SECOM dataset. The business question is whether anonymous process measurements can prioritize a limited quality-review queue. It combines Spark SQL data auditing with a careful, chronological classification comparison.

**The result is a useful limitation:** the selected model improved ranking over a no-information baseline, but its frozen review threshold detected only **1 of 22 test failures**. That evidence does not justify an operational pilot without a substantially stronger evaluation and an audit of signal availability.

Open the [executed notebook](Manufacturing_Quality_Screening_Databricks.ipynb) to review the code, measured outputs and explanations. **No Databricks account is needed to read the project or reproduce it locally.** The [Databricks source-format notebook](Manufacturing_Quality_Screening_Databricks.py) contains the same cells.

![Measured screening results](results/quality_screening_results.png)

## Experiment

- **Data:** 590 anonymous numeric measurements per entity; 104 recorded failures across the full 2008 dataset. The original archive and attribution are included.
- **Split:** train before September 1; validate during September; test from October 1. Identical timestamps stay in the same partition.
- **Preprocessing:** training-only missingness filtering, median imputation, missingness indicators and constant removal; scaling for logistic regression.
- **Comparison:** training-prior baseline, balanced logistic regression and balanced Extra Trees, with fixed model settings.
- **Selection:** highest validation average precision (AP). A score-only threshold fills at most 10% of the validation review queue, keeping ties together.
- **Test:** freeze both model and threshold. No post-selection refit or test-driven threshold changes.

## Measured results

The validation winner was **Balanced Extra Trees** (validation AP **0.0723**, compared with validation prevalence **0.0288**). All methods were scored on the same **359 October cases, including 22 failures**.

| Method | Test AP | ROC AUC | Reviewed | Failures found | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Training-prior baseline | 0.0613 | 0.5000 | 0 | 0 / 22 | 0.00% | — |
| Balanced logistic | 0.0753 | 0.5689 | 9 | 0 / 22 | 0.00% | 0.00% |
| **Balanced Extra Trees** | **0.0996** | **0.6257** | **16** | **1 / 22** | **4.55%** | **6.25%** |

The selected threshold reviewed **4.46%** of test cases, although it reviewed **10%** of validation cases. Its queue contained one recorded failure and 15 passes; 21 failures were missed. Its observed queue precision was **6.25%**, close to the overall test failure rate of **6.13%**; a useful precision gain is not established at this operating point. This illustrates why better aggregate ranking does not automatically produce a useful operating threshold. With only 22 test failures, one additional detection changes recall by 4.55 percentage points.

A constant-score baseline cannot fill the 10% queue while keeping equal scores together, so it reviews nobody; its precision is undefined. The baseline AP is the holdout prevalence. Accuracy is deliberately not the headline measure for this rare-outcome task.

## Business application and trade-offs

A manufacturing team could use this pattern to compare candidate review queues, their staffing load, detected problems and missed failures. The notebook shows the evidence needed to reject a weak configuration as well as compare models.

The recorded timestamp belongs to an in-house pass/fail test point. **The source does not establish that these measurements were available before that decision.** This is retrospective screening, not a verified pre-failure forecast. Anonymous features, unknown batch relationships, small failure counts, old observations and changing prevalence limit generalization. Class-weighted model scores are not calibrated failure probabilities.

Before a prospective pilot, an engineer would need current records, measurement-availability times, equipment/batch identifiers, outcome definitions, review costs and multiple later evaluation intervals. Neither savings nor causal physical explanations are established here.

## Run locally

Use **Python 3.12** and **Java 17+** (the recorded run used Java 21). From this repository:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.txt
python run_local.py
```

On Windows, activate with `.venv\Scripts\activate` instead. The runner provides local Apache Spark, executes every notebook code cell in order, and saves a fresh notebook and results under `artifacts/local_<timestamp>/`. It does not overwrite committed results. Dependency installation needs internet; subsequent runs use the bundled original dataset archive.

## Import into Databricks

1. Import `Manufacturing_Quality_Screening_Databricks.ipynb` or the source `.py` into a Python notebook.
2. Attach existing compute. Install missing modeling dependencies in the environment: `pandas`, `numpy`, `scikit-learn>=1.3`, `matplotlib`, `threadpoolctl`. **Do not install PySpark into Databricks.**
3. Run in order. If the repository's `data/secom.zip` is unavailable, the notebook downloads the official 1.9 MB UCI archive and verifies its hash. For offline use, upload that archive to an existing readable Volume and set `DATA_ARCHIVE` to its path.

Recorded outputs come from **actual local Spark 4.0.1 execution**, not a Databricks workspace. No persistent service tables or experiments are created. Classic workspace autologging is disabled before model fitting. Temporary driver output must be downloaded or copied into existing durable storage before compute stops.

## Files and reproducibility

- [Executed notebook](Manufacturing_Quality_Screening_Databricks.ipynb) and [Databricks source](Manufacturing_Quality_Screening_Databricks.py).
- [Original dataset archive](data/secom.zip), containing all three unmodified UCI source files.
- [Test metrics](results/test_metrics.csv), [validation metrics](results/validation_metrics.csv) and [row-level predictions](results/test_predictions.csv).
- [Feature audit](results/feature_audit.csv), [split summary](results/split_summary.csv), [selected-model errors](results/selected_model_errors.csv), configuration, environment and charts in `results/`.
- `run_local.py`, `requirements-local.txt` and `requirements-tested.txt` for reproduction.
- [Validation record](validation.json): all 10 code cells executed; archive/member hashes, Spark parity, chronology, fitted medians, queue-budget rules and prediction/confusion counts checked.
- `SHA256SUMS.json` records the publication file fingerprints.

The dataset page advertises 591 features. The original numeric measurement file actually contains **590 columns**, verified for all 1,567 rows; labels and timestamps come from a separate file. No synthetic observations were added.

## Sources and license

McCann, M. & Johnston, A. (2008). *SECOM* [Dataset]. UCI Machine Learning Repository. [DOI:10.24432/C54305](https://doi.org/10.24432/C54305).

- [Official dataset page](https://archive.ics.uci.edu/dataset/179/secom)
- [Databricks notebook import/export](https://docs.databricks.com/aws/en/notebooks/notebook-export-import)
- [scikit-learn: avoiding data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)

Project code uses the [MIT License](LICENSE). The dataset retains its [CC BY 4.0 license and attribution](DATA_ATTRIBUTION.md).
