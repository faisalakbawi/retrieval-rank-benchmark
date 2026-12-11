"""Compare two retrieval runs with paired, query-level resampling."""
import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean


def score(ranking, grades, k):
    def dcg(gains):
        return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains))

    gains = [grades.get(doc, 0) for doc in ranking[:k]]
    total = sum(g > 0 for g in grades.values())
    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    return {'recall': sum(g > 0 for g in gains) / total if total else 0.0,
            'mrr': next((1 / (i + 1) for i, g in enumerate(gains) if g > 0), 0.0),
            'ndcg': dcg(gains) / ideal if ideal else 0.0}


def compare(qrels, baseline, candidate, *, k=10, samples=2000, seed=42):
    if type(k) is not int or type(samples) is not int or k < 1 or samples < 2:
        raise ValueError('k must be positive and samples must be at least two')
    if not isinstance(qrels, dict) or not qrels or not all(isinstance(x, dict) for x in (baseline, candidate)):
        raise ValueError('expected three query-keyed objects and nonempty judgments')
    if set(qrels) != set(baseline) or set(qrels) != set(candidate):
        raise ValueError('query IDs must match across judgments and both runs; use [] for no results')
    rows = []
    for key in sorted(qrels):
        grades, a, b = qrels[key], baseline[key], candidate[key]
        if (not isinstance(grades, dict) or not grades
                or any(type(x) is not int or not 0 <= x <= 4 for x in grades.values())):
            raise ValueError(f'{key}: judgments must be a nonempty document map with integer grades 0 to 4')
        for ranking in (a, b):
            if (not isinstance(ranking, list) or not all(isinstance(d, str) and d for d in ranking)
                    or len(set(ranking)) != len(ranking)):
                raise ValueError(f'{key}: a ranking must be a list of unique, nonempty document IDs')
        rows.append({'id': key, 'baseline': score(a, grades, k), 'candidate': score(b, grades, k)})
    rng = random.Random(seed)
    metrics = {}
    for name in ('recall', 'mrr', 'ndcg'):
        a = [row['baseline'][name] for row in rows]
        b = [row['candidate'][name] for row in rows]
        differences = [y - x for x, y in zip(a, b)]
        distribution = sorted(mean(rng.choices(differences, k=len(rows))) for _ in range(samples))
        lo, hi = [distribution[round((samples - 1) * p)] for p in (0.025, 0.975)]
        metrics[name] = {'baseline': mean(a), 'candidate': mean(b), 'delta': mean(differences),
                         'paired_95_percentile_interval': [lo, hi],
                         'improved': sum(d > 0 for d in differences),
                         'regressed': sum(d < 0 for d in differences)}
    return {'queries': len(rows), 'k': k, 'samples': samples, 'seed': seed, 'metrics': metrics,
            'ndcg_regressions': sorted((row['id'] for row in rows
                                        if row['candidate']['ndcg'] < row['baseline']['ndcg']))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='JSON with qrels, baseline, and candidate objects')
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--samples', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    try:
        body = json.loads(args.input.read_text(encoding='utf-8'))
        if not isinstance(body, dict):
            raise ValueError('input must be a JSON object')
        result = compare(body['qrels'], body['baseline'], body['candidate'],
                         k=args.k, samples=args.samples, seed=args.seed)
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
