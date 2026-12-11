import json
import unittest
from pathlib import Path

from rankbench import score, compare


class RankTests(unittest.TestCase):
    def test_metrics_at_cutoff(self):
        result = score(['unknown', 'best', 'partial'], {'best': 3, 'partial': 1}, 2)
        self.assertEqual(result['recall'], 0.5)
        self.assertEqual(result['mrr'], 0.5)
        self.assertGreater(result['ndcg'], 0)
        self.assertLess(result['ndcg'], 1)

    def test_ideal_ranking(self):
        self.assertEqual(score(['a', 'b'], {'a': 3, 'b': 1}, 2),
                         {'recall': 1.0, 'mrr': 1.0, 'ndcg': 1.0})

    def test_no_relevant_docs(self):
        self.assertEqual(score(['x'], {'x': 0}, 3), {'recall': 0, 'mrr': 0, 'ndcg': 0})

    def test_alignment(self):
        with self.assertRaises(ValueError):
            compare({'q': {'a': 1}}, {'q': ['a']}, {})

    def test_duplicates(self):
        with self.assertRaises(ValueError):
            compare({'q': {'a': 1}}, {'q': ['a', 'a']}, {'q': []})

    def test_pairing(self):
        x = compare({'q1': {'a': 1}, 'q2': {'a': 1}},
                    {'q1': ['a'], 'q2': []}, {'q1': ['a'], 'q2': []}, samples=64)
        self.assertEqual(x['metrics']['mrr']['paired_95_percentile_interval'], [0, 0])

    def test_demo_shows_uncertainty_and_regressions(self):
        args = json.loads(Path('examples/runs.json').read_text())
        x = compare(**args, k=2)
        y = x['metrics']['ndcg']
        self.assertGreater(y['delta'], 0)
        self.assertLess(y['paired_95_percentile_interval'][0], 0)
        self.assertGreater(y['paired_95_percentile_interval'][1], 0)
        self.assertEqual(x['ndcg_regressions'], ['q06', 'q07', 'q08'])
        self.assertEqual(compare(**args, k=2), x)
