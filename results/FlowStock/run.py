"""Reproduce FlowStock via the official InventoryBench harness, in a new directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository', type=Path, help='InventoryBench checkout with LFS data')
    parser.add_argument('output', type=Path, help='new output directory')
    args = parser.parse_args()
    evaluation = args.repository.resolve() / 'eval'
    benchmark = args.repository.resolve() / 'benchmark'
    if not (evaluation / 'run_baseline_policy.py').is_file():
        parser.error('Expected eval/run_baseline_policy.py in the repository')
    if len(list(benchmark.rglob('train.csv'))) != 1320:
        parser.error('Expected all 1320 benchmark instances')
    os.environ.update(OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', OMP_NUM_THREADS='1')
    sys.path.insert(0, str(evaluation))
    import run_baseline_policy as official
    from policy import FlowStock

    output = args.output.resolve()
    output.mkdir(parents=True)
    official.ExamplePolicy = FlowStock
    official.run_all_instances(benchmark, output / 'results')
    if len(list((output / 'results').rglob('results.csv'))) != 1320:
        raise RuntimeError('Incomplete output, check the LFS files')
    subprocess.run(
        [sys.executable, '-B', evaluation / 'evaluate_results.py',
         '--benchmark-dir', benchmark, '--submission-dir', output],
        check=True
    )
    summary = json.loads((output / 'scores.json').read_text())
    if summary['total_instances'] != 1320:
        raise RuntimeError('Incomplete evaluation')

if __name__ == '__main__':
    main()
