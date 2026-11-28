"""Execute the Databricks-compatible notebook with a local Apache Spark session."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, help='New directory for this run; must not already exist.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    destination = (args.output_dir or root / 'artifacts' / f'local_{stamp}').resolve()
    destination.mkdir(parents=True, exist_ok=False)
    if shutil.which('java') is None:
        raise RuntimeError('Install Java 17 or newer and make java available on PATH.')
    os.environ.setdefault('SPARK_LOCAL_IP', '127.0.0.1')
    os.environ['PYSPARK_PYTHON'] = sys.executable

    import nbformat
    import matplotlib
    from pyspark.sql import SparkSession
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    from matplotlib_inline.backend_inline import configure_inline_support

    notebook = nbformat.read(root / 'Manufacturing_Quality_Screening_Databricks.ipynb', as_version=4)
    nbformat.validate(notebook)
    # Drop old output before execution so a partial run never appears complete.
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            cell.outputs = []
            cell.execution_count = None
    notebook.metadata.pop('execution_validation', None)
    output_notebook = destination / 'Manufacturing_Quality_Screening_Databricks.ipynb'
    nbformat.write(notebook, output_notebook)
    spark = (SparkSession.builder.master('local[2]').appName('manufacturing-quality-screening')
             .config('spark.ui.enabled', 'false').config('spark.sql.shuffle.partitions', '2')
             .getOrCreate())
    spark.sparkContext.setLogLevel('ERROR')
    shell = InteractiveShell.instance()
    shell.user_ns['spark'] = spark
    os.chdir(root)
    matplotlib.use('module://matplotlib_inline.backend_inline')
    configure_inline_support(shell, 'module://matplotlib_inline.backend_inline')
    count, started = 0, time.perf_counter()
    try:
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != 'code':
                continue
            count += 1
            with capture_output(stdout=True, stderr=True, display=True) as captured:
                result = shell.run_cell(cell.source, store_history=True)
            cell.execution_count = count
            if captured.stdout:
                cell.outputs.append(nbformat.v4.new_output('stream', name='stdout', text=captured.stdout))
            if captured.stderr:
                cell.outputs.append(nbformat.v4.new_output('stream', name='stderr', text=captured.stderr))
            for item in captured.outputs:
                cell.outputs.append(nbformat.v4.new_output('display_data', data=item.data, metadata=item.metadata))
            nbformat.write(notebook, output_notebook)
            error = result.error_before_exec or result.error_in_exec
            if error:
                raise error
            print(f'Completed code cell {count} (notebook cell {index + 1}).', flush=True)
        result_dir = destination / 'results'
        shutil.copytree(shell.user_ns['output_dir'], result_dir)
        validation = {
            'method': 'Sequential real IPython cell execution with local Apache Spark and CPU scikit-learn',
            'executed_code_cells': count,
            'elapsed_seconds': round(time.perf_counter() - started, 3),
            'databricks_workspace_execution': False,
            'persistent_service_writes': False,
            'environment': shell.user_ns['environment'],
            'checks': ['archive and original-member SHA256', 'row and target counts', 'Spark count and missingness parity', 'calendar partitions and timestamp ties', 'train-only fitted medians', 'validation review-budget constraint', 'row-level test export and confusion parity'],
        }
        notebook.metadata['execution_validation'] = validation
        nbformat.validate(notebook)
        nbformat.write(notebook, output_notebook)
        (destination / 'validation.json').write_text(json.dumps(validation, indent=2), encoding='utf-8')
        print(shell.user_ns['test_metrics'].to_string(index=False))
        print(f'Completed. Notebook and results: {destination}')
    finally:
        spark.stop()


if __name__ == '__main__':
    main()
