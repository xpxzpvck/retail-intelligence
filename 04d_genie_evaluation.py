#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path


def score(benchmarks, results):
    expected = {q['id'] for q in benchmarks}
    statuses = {}
    for row in results:
        key, value = row['id'], row['status'].strip().lower()
        if key not in expected or key in statuses or value not in {'pass', 'fail', 'pending'}:
            raise ValueError(f'Invalid or duplicate benchmark: {row}')
        statuses[key] = value
    passed = sum(v == 'pass' for v in statuses.values())
    failed = sum(v == 'fail' for v in statuses.values())
    reviewed = passed + failed
    return {'total': len(expected), 'passed': passed, 'failed': failed,
            'pending': len(expected) - reviewed,
            'accuracy_reviewed': passed / reviewed if reviewed else None,
            'coverage': reviewed / len(expected) if expected else None}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path)
    parser.add_argument('--benchmarks', type=Path, default=Path(__file__).parent / 'bi/genie_benchmarks.json')
    args = parser.parse_args()
    with args.results.open(newline='') as f:
        print(json.dumps(score(json.loads(args.benchmarks.read_text()), csv.DictReader(f)), indent=2))
