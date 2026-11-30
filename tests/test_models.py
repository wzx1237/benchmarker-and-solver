"""Offline integration of actual Transformers/PEFT using a tiny random Qwen."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

from experiment1.config import DEFAULTS

AVAILABLE = all(importlib.util.find_spec(name) for name in ('torch', 'transformers', 'peft'))


@unittest.skipUnless(AVAILABLE, 'Install requirements.txt for the real LoRA integration test')
class ModelTests(unittest.TestCase):
    def test_lora_training_save_load_and_generation(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
        from experiment1.models import HFModel
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as root:
            base = Path(root) / 'base'
            vocab = {'<pad>': 0, '<eos>': 1, '<unk>': 2, '####': 3, '5': 4, '2': 5,
                     '+': 6, '3': 7, 'Calculate': 8, 'exactly': 9, ':': 10}
            tokenizer = Tokenizer(WordLevel(vocab, unk_token='<unk>'))
            tokenizer.pre_tokenizer = Whitespace()
            fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token='<pad>',
                                           eos_token='<eos>', unk_token='<unk>')
            fast.chat_template = "{% for message in messages %}{{ message['role'] + ' ' + message['content'] + ' ' }}{% endfor %}{{ 'assistant ' if add_generation_prompt else '' }}"
            fast.save_pretrained(base)
            model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(vocab), hidden_size=16,
                intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                num_key_value_heads=2, max_position_embeddings=256, eos_token_id=1,
                pad_token_id=0, bos_token_id=1))
            model.save_pretrained(base)
            backend = HFModel(str(base), 'main', 42)
            config = {**DEFAULTS, 'max_steps': 2, 'gradient_accumulation': 1,
                      'sequence_length': 128, 'lora_rank': 2}
            output = Path(root) / 'adapter'
            metrics = backend.train([{'question': 'Calculate exactly: 2 + 3', 'answer': '5',
                                      'source': 'unit_test'}], output, config, 42)
            self.assertEqual(metrics['sequence_count'], 2)
            self.assertEqual(metrics['allocated_tokens'], 256)
            self.assertGreater(metrics['supervised_tokens'], 0)
            self.assertTrue(torch.isfinite(torch.tensor(metrics['train_loss'])))
            self.assertTrue(any(torch.count_nonzero(param).item() > 0
                                for name, param in backend.model.named_parameters() if "lora_B" in name))
            backend.model.eval()
            expected = backend.generate('2 + 3', seed=42, temperature=0, max_tokens=3)
            backend.close()
            loaded = HFModel(str(base), 'main', 42, adapter=str(output))
            self.assertEqual(loaded.generate('2 + 3', seed=42, temperature=0, max_tokens=3), expected)
            self.assertEqual(len(loaded.generate('2 + 3', seed=42, samples=4, max_tokens=3)), 4)
            loaded.close()
            # Exercise the normal multi-arm entry points using the real local model.
            from experiment1.pipeline import Experiment
            from experiment1.reference import FixtureModel, reference_data
            run_config = {**config, 'candidate_count': 40, 'total_examples': 100,
                          'training_seeds': [42], 'diagnostic_examples': 1, 'max_new_tokens': 3}
            experiment = Experiment(Path(root) / 'run', run_config)
            experiment.data(reference_data(300))
            experiment.generate(FixtureModel())
            experiment.import_judge([{**row, 'model': 'integration-test-fixture', 'revision': 'v1',
                'validity': 1, 'confidence': 1, 'learnability_level': 3}
                for row in experiment.export_judge()])
            experiment.score(FixtureModel())
            experiment.select()
            experiment.backend = lambda role, seed, adapter=None: HFModel(
                str(base), 'main', seed, adapter=adapter)
            experiment.train(('B1', 'B2', 'E1'))
            experiment.evaluate(('B0', 'B1', 'B2', 'E1'))
            report = experiment.analyze(('B0', 'B1', 'B2', 'E1'))
            self.assertIn('42/E1-B1/test', report['comparisons'])
            self.assertIn('42/E1-B2/test', report['comparisons'])
            self.assertEqual(report['training']['42/E1']['metrics']['allocated_tokens'], 256)
            experiment.train(('E1',))  # Completed arms are reusable.
            experiment.evaluate(('E1',))


if __name__ == '__main__':
    unittest.main()
