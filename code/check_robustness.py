"""Checks for Tables 4 and 5. Usage: python3 code/check_robustness.py results [--dense]."""
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median
import sys

METHODS = ('mlp', 'kan', 'fkan', 'rkan')
PROBLEMS = ('P4', 'P5', 'P7')
SEEDS = range(5)
KEYS = set(product(PROBLEMS, METHODS, SEEDS))


def load(folder, filename, block=None, variant=None):
    rows = {}
    with (folder / filename).open(newline='') as f:
        for r in csv.DictReader(f):
            p = r['problem'][:2]
            if p not in PROBLEMS or (block and (r['block'], r['variant']) != (block, variant)):
                continue
            k = p, r['method'], int(r['seed'])
            if k in rows:
                raise ValueError(('duplicate', filename, k))
            rows[k] = r
    if set(rows) != KEYS:
        raise ValueError((filename, set(rows) ^ KEYS))
    return rows


def column(rows, field):
    values = {k: float(r[field]) for k, r in rows.items()}
    if not all(isfinite(v) and v > 0 for v in values.values()):
        raise ValueError(field)
    return values


def stats(data, p, omit=None):
    med = {m: median(data[p, m, i] for i in SEEDS if i != omit) for m in METHODS}
    best = min(med.values())
    winners = '+'.join(m for m in METHODS if med[m] == best)
    return winners, max(med.values()) / best, *med.values()


def main(folder, dense):
    plain = column(load(folder, 'all_results.csv', 'nn', 'naive'), 'err_max')
    frob = column(load(folder, 'all_results.csv', 'nn', 'frob'), 'err_max')
    archive = load(folder, 'single_output.csv', 'single_output', 'sinput')
    single = column(archive, 'err_max')
    datasets = {'plain': plain, 'frob': frob, 'single': single}
    for p, m in product(PROBLEMS, METHODS):
        a = [plain[p, m, i] for i in SEEDS]
        b = [frob[p, m, i] for i in SEEDS]
        print(p, m, 'best plain / worst Frobenius', min(a)/max(b), 'median ratio', median(a)/median(b))
    if dense:
        records = load(folder, 'single_dense.csv')
        old, new = (column(records, key) for key in ('original_grid', 'dense_grid'))
        if any(records[k]['ndof'] != archive[k]['ndof'] for k in KEYS):
            raise ValueError('parameter counts differ')
        print('Exact matches on original grid:', sum(old[k] == single[k] for k in KEYS), '/', len(KEYS))
        print('Largest relative discrepancy:', max(abs(old[k]/single[k]-1) for k in KEYS))
        datasets.update(rerun=old, dense=new)
        for p in PROBLEMS:
            print(p, 'max dense / original', max((new[k]/old[k],k) for k in KEYS if k[0]==p))
    with (folder / 'robustness.csv').open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['variant','problem','omitted_seed','winner','max_min',*METHODS])
        for name, data in datasets.items():
            for p in PROBLEMS:
                all_seeds = stats(data,p)
                out.writerow([name,p,'none',*all_seeds])
                tests = [stats(data,p,i) for i in SEEDS]
                for i, result in enumerate(tests):
                    out.writerow([name,p,i,*result])
                spreads = [v[1] for v in tests]
                print(name, p, all_seeds[:2], 'omissions:', min(spreads), max(spreads),
                      'MLP wins:', sum(v[0]=='mlp' for v in tests))


if __name__ == '__main__':
    main(Path(sys.argv[1]), '--dense' in sys.argv)
