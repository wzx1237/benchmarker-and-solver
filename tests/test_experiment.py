import copy
import json
import tempfile
import unittest
from pathlib import Path

from experiment1.audit import audit
from experiment1.config import DEFAULTS
from experiment1.core import (bootstrap_delta, correct, example, prepare, rank_select,
                              validate_judgment, verify)
from experiment1.pipeline import Experiment
from experiment1.reference import FixtureModel, reference_data


class CoreTests(unittest.TestCase):
    def test_exact_verifier_and_attack_rejection(self):
        self.assertEqual(verify('(1 / 3) + (1 / 6)')[0], '1/2')
        for expression in ('__import__("os").system("id")', '2**100', '1/0', '101+1', '1.5+1', 'True+1'):
            with self.subTest(expression=expression), self.assertRaises((ValueError, ZeroDivisionError)):
                verify(expression)
        with self.assertRaises(ValueError):
            example({'expression': '2+3', 'answer': '6'})

    def test_answers_are_final_and_exact(self):
        self.assertTrue(correct('work: 1/3 + 1/6\n#### 0.5', '1/2'))
        self.assertFalse(correct('I saw 1/2 in the question.', '1/2'))
        self.assertFalse(correct('#### 0.5 or 1', '1/2'))

    def test_commutative_dedup_and_transfer_isolation(self):
        self.assertEqual(example({'expression': '2+3', 'answer': 5})['id'],
                         example({'expression': '3 + 2', 'answer': 5})['id'])
        rows = reference_data(300)
        rows.append({'expression': '(1+2)/3', 'answer': '1', 'source': 'audit'})
        splits = prepare(rows, 42)
        ids = [r['id'] for items in splits.values() for r in items]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(any(r['expression'] == '(1+2)/3' for r in splits['transfer']))
        self.assertTrue(all('/' not in r['expression'] for r in splits['train']))
        self.assertEqual(splits, prepare(rows, 42))

    def test_reward_ablation_and_balancing(self):
        rows = []
        for skill in ['addition', 'multiplication']:
            for i, (v, p, learn) in enumerate([(1, .75, 1), (.6, 0, .5), (1, .25, .1)]):
                rows.append({'id': skill+str(i), 'skill': skill, 'validity': v,
                             'confidence': 1, 'pass_rate': p, 'learnability': learn})
        self.assertTrue(all(r['id'].endswith('1') for r in rank_select(rows, 'E1', 2, 42)))
        self.assertTrue(all(r['id'].endswith('2') for r in rank_select(rows, 'A_validity', 2, 42)))
        with self.assertRaises(ValueError):
            rank_select(rows, 'E1', 20, 42)
        self.assertEqual(rank_select(rows, 'B2', 4, 42), rank_select(rows, 'B2', 4, 42))

    def test_judge_audit_and_paired_interval(self):
        result = audit([{'id': 'a', 'validity': .9, 'valid_label': 1, 'label_source': 'exact'},
                        {'id': 'b', 'validity': .8, 'valid_label': 0, 'label_source': 'exact'}])
        self.assertEqual(result['false_positive_rate'], 1)
        self.assertAlmostEqual(result['brier'], .325)
        self.assertEqual(bootstrap_delta([1, 1], [0, 0], 1)['ci95_pp'], [100, 100])


class PipelineTests(unittest.TestCase):
    def test_full_data_workflow_resume_and_frozen_inputs(self):
        with tempfile.TemporaryDirectory() as root:
            config = {**DEFAULTS, 'candidate_count': 40, 'total_examples': 100,
                      'training_seeds': [42], 'diagnostic_examples': 3}
            exp = Experiment(root, config)
            rows = reference_data(300)
            exp.data(rows)
            candidates = exp.generate(FixtureModel())
            self.assertEqual(len(candidates['accepted']), 40)
            requests = exp.export_judge()
            judgments = [{**r, 'model': 'fixture', 'revision': 'v1', 'validity': 1,
                          'confidence': 1, 'learnability_level': 3} for r in requests]
            bad = copy.deepcopy(judgments)
            bad[0]['validity'] = float('nan')
            with self.assertRaises(ValueError):
                exp.import_judge(bad)
            exp.import_judge(judgments)
            exp.score(FixtureModel())
            selections = exp.select()['42']
            for arm, selected in selections.items():
                self.assertEqual(len(selected), 100)
                self.assertEqual(sum(r['source'] == 'frozen_benchmarker' for r in selected),
                                 0 if arm == 'B1' else 10)
            exp.evaluate(('B0',), FixtureModel)
            report = exp.analyze(('B0',))
            self.assertEqual(report['across_seeds']['B0']['seed_count'], 1)
            self.assertEqual(exp.generate(FixtureModel()), candidates)
            self.assertEqual(exp.select()['42'], selections)
            with self.assertRaises(ValueError):
                exp.data(rows[:-1])
            with self.assertRaises(ValueError):
                Experiment(root, {**config, 'seed': 999})
            path = Path(root) / 'scores.json'
            corrupt = json.loads(path.read_text())
            corrupt['result']['rows'][0]['pass_rate'] = 99
            path.write_text(json.dumps(corrupt))
            with self.assertRaises(ValueError):
                exp.load('scores')


if __name__ == '__main__':
    unittest.main()
