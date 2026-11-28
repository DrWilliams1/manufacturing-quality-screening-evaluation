# Databricks notebook source

# MAGIC %md
# MAGIC # Manufacturing Quality Screening
# MAGIC ## A chronological experiment with real SECOM production measurements
# MAGIC **Business question:** can anonymous process measurements prioritize a limited quality-review queue better than a no-information baseline?
# MAGIC 
# MAGIC This is a **retrospective screening experiment**, not a verified pre-failure forecast. UCI describes the timestamps as in-house test points; the sensor availability times are unknown. Deployment would require confirming that every signal is available before the decision and measuring review costs.
# MAGIC 
# MAGIC The dataset contains 1,567 real production entities recorded in 2008. Each row has 590 numeric measurements and a pass/fail label. The UCI page says 591 features; the original measurement file has 590, which this notebook verifies. A public archive is bundled with the repository; a verified official download is used only when that archive is unavailable.
# MAGIC 
# MAGIC **Execution:** actual outputs were generated using local Apache Spark and CPU scikit-learn. This notebook is compatible with Databricks Python notebooks but has not been executed in a Databricks workspace. No GPU, API key or paid account is required for local reproduction.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Setup and fixed protocol
# MAGIC In Databricks, import the `.ipynb` or source `.py`, attach existing Python compute, and run in order. Install missing modeling libraries in the environment: `pandas`, `numpy`, `scikit-learn>=1.3`, `matplotlib`, `threadpoolctl`. Keep Databricks' built-in Spark. For local execution, use `python run_local.py` after installing `requirements-local.txt` and Java 17+.
# MAGIC 
# MAGIC Fixed choices: train before **September 1, 2008**; validate in September; test from October 1 onward. Calendar boundaries keep identical timestamps together. Compare a training-prior baseline, balanced logistic regression, and balanced Extra Trees. Select by September average precision (AP). Choose a score threshold that uses at most **10% of September cases**, then freeze both model and threshold. **Do not refit after threshold selection** because that can change the score scale. Test review volume may differ from 10% under distribution shift.

# COMMAND ----------

from pathlib import Path
import hashlib, io, json, math, platform, tempfile, urllib.request, zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn, scipy
from IPython.display import display
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, confusion_matrix
from threadpoolctl import threadpool_limits

SEED = 42
VALIDATION_START = pd.Timestamp('2008-09-01')
TEST_START = pd.Timestamp('2008-10-01')
REVIEW_BUDGET = 0.10
MAX_TRAIN_MISSING_FRACTION = 0.50
# Optionally supply an existing local/Unity Catalog Volume archive path.
DATA_ARCHIVE = ''
DATA_URL = 'https://archive.ics.uci.edu/static/public/179/secom.zip'
ARCHIVE_SHA256 = 'eea568baf3c2229096d7d294cf0b096b5502bd96d92c0b80a65b84714059be8e'
# Prevent a classic Databricks workspace from implicitly logging the fitting calls.
try:
    import mlflow
    mlflow.autolog(disable=True)
except ImportError:
    pass
if 'spark' not in globals():
    raise RuntimeError('Attach Databricks compute, or use run_local.py to provide local Spark.')
environment = {'python': platform.python_version(), 'spark': spark.version,
               'pandas': pd.__version__, 'numpy': np.__version__,
               'scikit_learn': sklearn.__version__, 'scipy': scipy.__version__, 'seed': SEED}
output_dir = Path(tempfile.mkdtemp(prefix='quality_screening_'))
print('Results directory:', output_dir)
print(json.dumps(environment, indent=2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Read and verify the original data
# MAGIC Load the repository's archive when present, so local runs need no data download. Importing only this notebook into Databricks requires one 1.9 MB download from UCI, unless `DATA_ARCHIVE` points to an uploaded copy. Check both the archive and member hashes before parsing. The archive is read in memory; no archive paths are extracted to disk.

# COMMAND ----------

archive_path = Path(DATA_ARCHIVE) if DATA_ARCHIVE else Path('data/secom.zip')
if archive_path.is_file():
    archive_bytes = archive_path.read_bytes()
    data_route = 'bundled or explicitly supplied archive'
else:
    if DATA_ARCHIVE:
        raise FileNotFoundError(archive_path)
    with urllib.request.urlopen(DATA_URL, timeout=60) as response:
        archive_bytes = response.read()
    data_route = 'official UCI download'
assert hashlib.sha256(archive_bytes).hexdigest() == ARCHIVE_SHA256, 'Archive fingerprint differs.'
MEMBER_HASHES = {
    'secom.data': '20f0e7ee434f7dcbae0eea9ffff009a2b57f42d6b0dc9a5bd4f00782c0a3374c',
    'secom_labels.data': '126884cf453705c9e61a903fe906f0665a3b45ce3639e621edc5c93c89627e03',
    'secom.names': '6d91b0b46cdee03064ee3e3112f937c1b3f7fcd9933575794ec07974e6f1ea59',
}
with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
    members = {name: archive.read(name) for name in MEMBER_HASHES}
for name, expected in MEMBER_HASHES.items():
    assert hashlib.sha256(members[name]).hexdigest() == expected, name
X_raw = pd.read_csv(io.BytesIO(members['secom.data']), sep=r'\s+', header=None)
X_raw.columns = [f'sensor_{i:03d}' for i in range(X_raw.shape[1])]
label_file = pd.read_csv(io.BytesIO(members['secom_labels.data']), sep=r'\s+', header=None,
                         names=['source_label', 'test_time'])
assert X_raw.shape == (1567, 590) and len(label_file) == len(X_raw)
assert set(label_file.source_label) == {-1, 1}
assert not np.isinf(X_raw.to_numpy()).any()
meta = pd.DataFrame({'source_row_id': np.arange(len(X_raw)),
                     'test_time': pd.to_datetime(label_file.test_time, format='%d/%m/%Y %H:%M:%S'),
                     'failure': (label_file.source_label == 1).astype(int)})
assert meta.test_time.notna().all() and meta.test_time.is_monotonic_increasing
assert int(meta.failure.sum()) == 104
meta['split'] = np.select([meta.test_time < VALIDATION_START, meta.test_time < TEST_START],
                          ['train', 'validation'], default='test')
print('Data route:', data_route)
print(f'{len(X_raw):,} rows; {X_raw.shape[1]} numeric measurements; {meta.failure.sum()} failures.')
print('Time range:', meta.test_time.min(), 'through', meta.test_time.max())
print('Rows sharing a previously seen timestamp:', meta.test_time.duplicated().sum())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Spark ingestion and SQL audit
# MAGIC Use an explicit schema and a numeric array for the 590 measurements. Missing numeric values become null array elements. Timestamps remain their original local clock labels because the source supplies no timezone. They are used for ordering, never as a model feature.
# MAGIC 
# MAGIC Spark validates row counts, array lengths and missingness. SQL produces the split-level review population. Modeling runs on the driver because this dataset is small; distributing a 1,567-row fit would add complexity without a demonstrated benefit.

# COMMAND ----------

from pyspark.sql.types import StructType, StructField, LongType, StringType, ArrayType, DoubleType
schema = StructType([
    StructField('source_row_id', LongType(), False),
    StructField('test_time_label', StringType(), False),
    StructField('failure', LongType(), False),
    StructField('split', StringType(), False),
    StructField('sensors', ArrayType(DoubleType(), containsNull=True), False),
])
spark_rows = [
    (int(m.source_row_id), m.test_time.strftime('%Y-%m-%d %H:%M:%S'), int(m.failure), m.split,
     [None if pd.isna(v) else float(v) for v in X_raw.iloc[int(m.source_row_id)].to_numpy()])
    for m in meta.itertuples(index=False)
]
measurements_spark = spark.createDataFrame(spark_rows, schema)
measurements_spark.createOrReplaceTempView('secom_measurements')
audit = spark.sql("""
SELECT COUNT(*) AS n_rows, SUM(failure) AS n_failures,
       MIN(size(sensors)) AS min_width, MAX(size(sensors)) AS max_width,
       SUM(size(filter(sensors, x -> x IS NULL))) AS missing_measurements
FROM secom_measurements
""").first().asDict()
assert audit['n_rows'] == len(X_raw) and audit['n_failures'] == int(meta.failure.sum())
assert audit['min_width'] == audit['max_width'] == 590
assert audit['missing_measurements'] == int(X_raw.isna().sum().sum())
split_summary = spark.sql("""
SELECT split, COUNT(*) AS n_rows, SUM(failure) AS failures,
       AVG(failure) AS failure_rate, MIN(test_time_label) AS first_time,
       MAX(test_time_label) AS last_time
FROM secom_measurements GROUP BY split
""").toPandas().set_index('split').loc[['train', 'validation', 'test']].reset_index()
display(split_summary)
print('Spark parity checks:', audit)
split_summary.to_csv(output_dir / 'split_summary.csv', index=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Train-only feature preparation
# MAGIC Remove measurements with more than 50% missing values **using training rows only**. Keep this mask frozen. Each model pipeline fits median imputation, missingness indicators and zero-variance removal on training data. Logistic regression also standardizes retained features.
# MAGIC 
# MAGIC Do not turn missing values into observed zeros, fit an imputer on all rows, or oversample before splitting. Anonymous measurements have no documented physical units here, so no domain-unit interpretation is asserted.

# COMMAND ----------

masks = {name: meta.split.eq(name) for name in ['train', 'validation', 'test']}
assert meta.loc[masks['train'], 'test_time'].max() < meta.loc[masks['validation'], 'test_time'].min()
assert meta.loc[masks['validation'], 'test_time'].max() < meta.loc[masks['test'], 'test_time'].min()
assert meta.groupby('test_time')['split'].nunique().max() == 1
train_missing = X_raw.loc[masks['train']].isna().mean()
retained_columns = train_missing.index[train_missing <= MAX_TRAIN_MISSING_FRACTION].tolist()
assert retained_columns and set(retained_columns).issubset(X_raw.columns)
X = {name: X_raw.loc[mask, retained_columns].copy() for name, mask in masks.items()}
y = {name: meta.loc[mask, 'failure'].to_numpy() for name, mask in masks.items()}
feature_audit = pd.DataFrame({'feature': X_raw.columns,
    'training_missing_fraction': train_missing.to_numpy(),
    'retained_by_missingness_rule': X_raw.columns.isin(retained_columns)})
feature_audit.to_csv(output_dir / 'feature_audit.csv', index=False)
print(f'Retained {len(retained_columns)} / 590 measurements before imputation and constant removal.')
display(feature_audit.sort_values('training_missing_fraction', ascending=False).head(12))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
split_summary.plot.bar(x='split', y='failure_rate', legend=False, ax=axes[0], color='#1f6f8b')
axes[0].set_ylabel('Observed failure proportion'); axes[0].set_title('Class balance changes over time')
axes[0].tick_params(axis='x', rotation=0)
axes[1].hist(train_missing, bins=20, color='#d88c35', edgecolor='white')
axes[1].axvline(MAX_TRAIN_MISSING_FRACTION, color='#a12c38', linestyle='--', label='Training exclusion cutoff')
axes[1].set_xlabel('Missing fraction in training'); axes[1].set_ylabel('Number of measurements')
axes[1].set_title('Train-only missingness audit'); axes[1].legend()
fig.tight_layout(); fig.savefig(output_dir / 'data_quality.png', dpi=160); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Fit the specified candidates
# MAGIC The baseline assigns every case the training failure rate and cannot rank a useful review queue. The two learned candidates are fixed before reading test performance. Logistic regression trades flexibility for a regularized linear score; Extra Trees allows nonlinear interactions but may be unstable with few failures. Class weights affect fitting; they do **not** establish calibrated failure probabilities.

# COMMAND ----------

def preprocessing(scale=False):
    steps = [('impute', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True)),
             ('remove_constants', VarianceThreshold())]
    if scale:
        steps.append(('scale', StandardScaler()))
    return steps
models = {
    'Training-prior baseline': DummyClassifier(strategy='prior'),
    'Balanced logistic': Pipeline(preprocessing(scale=True) + [('model', LogisticRegression(
        C=0.1, class_weight='balanced', max_iter=5000, solver='lbfgs', random_state=SEED))]),
    'Balanced Extra Trees': Pipeline(preprocessing() + [('model', ExtraTreesClassifier(
        n_estimators=300, min_samples_leaf=5, max_features='sqrt', class_weight='balanced',
        random_state=SEED, n_jobs=2))]),
}
with threadpool_limits(limits=2):
    for name, model in models.items():
        model.fit(X['train'], y['train'])
        print('Fitted:', name)
# The fitted medians must be exactly the medians from training, never future rows.
expected_medians = X['train'].median().to_numpy()
for name in ['Balanced logistic', 'Balanced Extra Trees']:
    np.testing.assert_allclose(models[name].named_steps['impute'].statistics_, expected_medians)
print('Train-only imputer statistics verified.')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Lock model selection and review thresholds on validation
# MAGIC Average precision summarizes the ranked precision-recall trade-off and must be compared with prevalence. ROC AUC is shown as a secondary measure. Thresholds use **scores only** to fill up to 10% of the validation queue; tied scores are kept together, so the queue can be smaller. A constant-score baseline flags nobody under this rule. Thresholds are frozen before test scoring, with no test-driven model or budget changes.

# COMMAND ----------

def budget_threshold(scores, budget_fraction):
    scores = np.asarray(scores, dtype=float)
    capacity = int(np.floor(len(scores) * budget_fraction))
    candidates = np.r_[np.inf, np.unique(scores)]
    feasible = [float(t) for t in candidates if int((scores >= t).sum()) <= capacity]
    return min(feasible)  # Lowest feasible threshold fills the most available slots.

def summarize(name, labels, scores, threshold, split):
    flags = np.asarray(scores) >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, flags, labels=[0, 1]).ravel()
    reviewed = int(flags.sum())
    return {'method': name, 'split': split, 'n_cases': len(labels), 'failures': int(np.sum(labels)),
            'average_precision': float(average_precision_score(labels, scores)),
            'roc_auc': float(roc_auc_score(labels, scores)),
            'reviewed': reviewed, 'review_fraction': float(flags.mean()),
            'recall': float(tp / (tp + fn)), 'precision': float(tp / reviewed) if reviewed else np.nan,
            'true_positive': int(tp), 'false_positive': int(fp),
            'false_negative': int(fn), 'true_negative': int(tn),
            'threshold': float(threshold)}
validation_scores = {name: model.predict_proba(X['validation'])[:, 1] for name, model in models.items()}
thresholds = {name: budget_threshold(scores, REVIEW_BUDGET) for name, scores in validation_scores.items()}
validation_metrics = pd.DataFrame([summarize(name, y['validation'], scores, thresholds[name], 'validation')
                                   for name, scores in validation_scores.items()])
# Stable model order breaks any exact AP tie; no test information enters this decision.
selected_method = validation_metrics.sort_values('average_precision', ascending=False, kind='stable').iloc[0]['method']
assert (validation_metrics.reviewed <= int(len(y['validation']) * REVIEW_BUDGET)).all()
assert all(model.classes_.tolist() == [0, 1] for model in models.values())
display(validation_metrics)
print('LOCKED method:', selected_method)
print('LOCKED threshold:', thresholds[selected_method])
print('No model refit follows validation.')
validation_metrics.to_csv(output_dir / 'validation_metrics.csv', index=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. One held-out evaluation
# MAGIC Score the October partition with the frozen fitted models and validation thresholds. Review fraction on this later interval is an observed result, not a guaranteed operational quota. The final selection remains the validation winner even if a different model scores higher in October. This single historical split gives a limited estimate: the holdout contains only 22 failures.

# COMMAND ----------

test_scores = {name: model.predict_proba(X['test'])[:, 1] for name, model in models.items()}
test_metrics = pd.DataFrame([summarize(name, y['test'], scores, thresholds[name], 'test')
                             for name, scores in test_scores.items()])
test_metrics['selected_on_validation'] = test_metrics.method.eq(selected_method)
assert test_metrics.selected_on_validation.sum() == 1
predictions = pd.concat([
    meta.loc[masks['test'], ['source_row_id', 'test_time', 'failure']].assign(
        method=name, score=scores, flagged=scores >= thresholds[name],
        selected_on_validation=(name == selected_method))
    for name, scores in test_scores.items()], ignore_index=True)
assert len(predictions) == len(y['test']) * len(models)
assert not predictions.duplicated(['source_row_id', 'method']).any()
assert predictions.score.between(0, 1).all()
display(test_metrics)
chosen = test_metrics.loc[test_metrics.selected_on_validation].iloc[0]
prevalence = float(np.mean(y['test']))
print(f'Selected method: {selected_method}')
print(f'Test AP {chosen.average_precision:.3f}; no-information AP {prevalence:.3f}.')
print(f'Frozen threshold reviews {chosen.reviewed}/{chosen.n_cases} cases ({chosen.review_fraction:.1%}), '
      f'finding {chosen.true_positive}/{chosen.failures} failures ({chosen.recall:.1%} recall).')
print(f'One additional detected failure changes test recall by {1 / len(y["test"][y["test"] == 1]):.1%}.')
test_metrics.to_csv(output_dir / 'test_metrics.csv', index=False)
predictions.to_csv(output_dir / 'test_predictions.csv', index=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Plot ranking quality and review trade-offs
# MAGIC The dashed line is the holdout failure prevalence, the expected precision of random ranking. A large gap between validation and test review volume signals that a fixed numeric threshold may not preserve staffing capacity. AP compares ranking; the confusion counts answer what the frozen queue would have contained.

# COMMAND ----------

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
colors = {'Training-prior baseline': '#777777', 'Balanced logistic': '#196f93', 'Balanced Extra Trees': '#bb5637'}
for name, scores in test_scores.items():
    if name == 'Training-prior baseline':
        continue
    precision, recall, _ = precision_recall_curve(y['test'], scores)
    ap = float(test_metrics.loc[test_metrics.method.eq(name), 'average_precision'].iloc[0])
    axes[0].step(recall, precision, where='post', label=f'{name} (AP {ap:.3f})', color=colors[name])
axes[0].axhline(prevalence, color='#777777', linestyle='--', label=f'Prevalence {prevalence:.3f}')
axes[0].set(xlabel='Recall', ylabel='Precision', title='October holdout: ranking performance', xlim=(0, 1), ylim=(0, 1))
axes[0].legend(fontsize=8)
positions = np.arange(len(test_metrics))
axes[1].bar(positions - .18, test_metrics.review_fraction, width=.36, label='Fraction reviewed', color='#196f93')
axes[1].bar(positions + .18, test_metrics.recall, width=.36, label='Failure recall', color='#bb5637')
axes[1].axhline(REVIEW_BUDGET, color='#555555', linestyle=':', label='Validation review budget')
axes[1].set_xticks(positions, ['Prior baseline', 'Logistic', 'Extra Trees'])
axes[1].set(ylim=(0, 1), ylabel='Proportion', title='Frozen thresholds: test workload and recall')
axes[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(output_dir / 'quality_screening_results.png', dpi=160); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Inspect costly errors without inventing a cost model
# MAGIC False negatives are failed entities that the queue missed; false positives consume review capacity despite passing the recorded test. Retain row identifiers so each example can be traced to the original public source. The score is not a calibrated probability. No dollar savings or physical causes can be inferred from these anonymous records.

# COMMAND ----------

selected_predictions = predictions.loc[predictions.selected_on_validation].copy()
selected_predictions['outcome'] = np.select([
    selected_predictions.flagged & selected_predictions.failure.eq(1),
    selected_predictions.flagged & selected_predictions.failure.eq(0),
    ~selected_predictions.flagged & selected_predictions.failure.eq(1)],
    ['true_positive', 'false_positive', 'false_negative'], default='true_negative')
error_examples = selected_predictions.loc[selected_predictions.outcome.isin(['false_positive', 'false_negative'])]
error_examples = error_examples.sort_values(['outcome', 'score'], ascending=[True, False])
display(error_examples.groupby('outcome', sort=False).head(5))
error_examples.to_csv(output_dir / 'selected_model_errors.csv', index=False)
# Recalculate the chosen confusion counts from the exported row-level audit table.
for label in ['true_positive', 'false_positive', 'false_negative', 'true_negative']:
    assert int(selected_predictions.outcome.eq(label).sum()) == int(chosen[label])
assert set(predictions.source_row_id) == set(meta.loc[masks['test'], 'source_row_id'])
print('Exported prediction IDs and confusion counts verified.')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Save configuration and interpret the result
# MAGIC All results are newly written to a temporary output directory, avoiding accidental replacement of prior experiments. `run_local.py` copies them to a durable run folder. In Databricks, download the files or copy them into an existing writable Volume; local driver files may disappear when compute stops. This notebook creates no persistent service tables, experiments or cloud resources.

# COMMAND ----------

configuration = {
    'dataset': 'UCI SECOM', 'source_url': DATA_URL, 'archive_sha256': ARCHIVE_SHA256,
    'raw_shape': list(X_raw.shape), 'source_member_sha256': MEMBER_HASHES,
    'target': '1=failure; 0=pass (mapped from original +1/-1)',
    'timestamp_policy': 'Original test-point clock labels; no source timezone or sensor availability times.',
    'train_before': str(VALIDATION_START), 'test_from': str(TEST_START),
    'validation_review_budget': REVIEW_BUDGET, 'maximum_training_missing_fraction': MAX_TRAIN_MISSING_FRACTION,
    'retained_columns': retained_columns, 'selection_metric': 'validation average precision',
    'selected_method': selected_method, 'refit_after_selection': False,
    'thresholds': {k: (float(v) if np.isfinite(v) else None) for k, v in thresholds.items()},
    'infinite_threshold_meaning': 'None means positive infinity, so no records are flagged.',
    'logistic': {'C': 0.1, 'class_weight': 'balanced', 'max_iter': 5000, 'solver': 'lbfgs'},
    'extra_trees': {'n_estimators': 300, 'min_samples_leaf': 5, 'max_features': 'sqrt', 'class_weight': 'balanced'},
    'seed': SEED,
}
(output_dir / 'configuration.json').write_text(json.dumps(configuration, indent=2), encoding='utf-8')
(output_dir / 'environment.json').write_text(json.dumps(environment, indent=2), encoding='utf-8')
print('Measured result:', selected_method, 'AP =', round(chosen.average_precision, 4))
print('Illustrative review queue:', int(chosen.reviewed), 'cases; detected failures:', int(chosen.true_positive))
print('Results written:', ', '.join(sorted(p.name for p in output_dir.iterdir())))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Recorded finding
# MAGIC The validation-selected Extra Trees model achieved **test AP 0.0996**, above the no-information AP of **0.0613**. Its frozen threshold nevertheless flagged only **16 of 359** test cases and found **1 of 22 failures**: **4.55% recall**, **6.25% precision**, 15 false positives and 21 false negatives. That queue precision is close to the test failure prevalence of 6.13%. The threshold used 10% of validation capacity but only 4.46% in October. These results do **not** support this configuration as a useful operational review tool; they demonstrate the need to evaluate both ranking and the chosen operating point without tuning on the holdout.
# MAGIC 
# MAGIC ## Explain the trade-offs
# MAGIC - **Why AP instead of accuracy?** Passing every entity can look accurate when failures are uncommon, while detecting none.
# MAGIC - **Why calendar splits?** They expose temporal changes and prevent identical timestamps from crossing partitions. Related production batches remain unknown; correlation can still inflate apparent evidence.
# MAGIC - **Why a frozen threshold?** It makes the test workload measurable without tuning on the holdout. A fixed threshold may exceed or underfill a future review budget.
# MAGIC - **Why no post-selection refit?** Refitting can move the score scale and invalidate the chosen threshold; recalibration needs another independent interval.
# MAGIC - **Why train-only filtering?** Future missingness must not influence which measurements a historical system would have retained.
# MAGIC - **Why no deployment claim?** Signals are anonymous, availability times and engineering costs are missing, and the holdout has few failures. Class-weighted scores are not calibrated probabilities.
# MAGIC 
# MAGIC **Business next step:** with a process engineer, establish sensor availability, equipment/batch identifiers, current outcome definitions and review costs. Freeze an evaluation plan across multiple later periods, then compare a score queue with the existing review process. Assess precision, missed failures, capacity stability and drift before any operational pilot. Do not treat feature importance as a causal explanation.
# MAGIC 
# MAGIC ## Sources and attribution
# MAGIC McCann, M. & Johnston, A. (2008). *SECOM* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C54305](https://doi.org/10.24432/C54305). Licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original archive is unchanged; parsing, feature preparation and analysis are project additions.
# MAGIC 
# MAGIC [Official dataset](https://archive.ics.uci.edu/dataset/179/secom) · [Official archive](https://archive.ics.uci.edu/static/public/179/secom.zip) · [Databricks notebook import/export](https://docs.databricks.com/aws/en/notebooks/notebook-export-import) · [scikit-learn pipeline guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)
