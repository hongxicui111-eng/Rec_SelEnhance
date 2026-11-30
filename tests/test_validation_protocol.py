"""Exercise the training entry point with fake model/data backends, without GPU."""
import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


class ValidationProtocolTests(unittest.TestCase):
    def run_script(self, extra=(), execute=True, test_max=30):
        reads, evaluations = [], []
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)

        def module(name, **attrs):
            result = types.ModuleType(name)
            result.__dict__.update(attrs)
            return result

        class Model:
            def __init__(self, args):
                pass
            def load_state_dict(self, state):
                pass

        class Trainer:
            def __init__(self, model, train, valid, test, args):
                self.model, self.args = model, args
            def train(self, epoch):
                pass
            def valid(self, epoch, full_sort):
                evaluations.append('validation')
                return [0.2], "{'Epoch': 0, 'NDCG@5': '0.2', 'NDCG@10': '0.3'}"
            def test(self, epoch, full_sort):
                evaluations.append('test')
                return [0.9], "{'Epoch': 0, 'NDCG@5': '0.9', 'NDCG@10': '0.9'}"
            def load(self, filename):
                pass

        class EarlyStopping:
            def __init__(self, filename, **kwargs):
                self.filename, self.early_stop = filename, False
            def __call__(self, *args):
                Path(self.filename).write_bytes(b'checkpoint')

        def sequences(filename):
            reads.append(filename)
            return [[1, 2, 3]], test_max if filename.endswith('_test.txt') else 30, None

        torch = module('torch', cuda=types.SimpleNamespace(is_available=lambda: False),
                       load=lambda *a, **kw: {'item_embeddings.weight': types.SimpleNamespace(shape=(32, 64))})
        data = module('torch.utils.data', DataLoader=lambda *a, **kw: object(),
                      RandomSampler=lambda *a: object(), SequentialSampler=lambda *a: object())
        modules = {
            'torch': torch, 'torch.utils': module('torch.utils'), 'torch.utils.data': data,
            'numpy': module('numpy', array=lambda value: value),
            'datasets': module('datasets', SRDataset=lambda *a: object(), DNSDataset=lambda *a: object()),
            'models': module('models', SASRec=Model), 'trainers': module('trainers', FinetuneTrainer=Trainer),
            'utils': module('utils', set_seed=lambda value: None,
                            check_path=lambda value: Path(value).mkdir(parents=True, exist_ok=True),
                            get_user_seqs=sequences, generate_rating_matrix=lambda *a: object(),
                            EarlyStopping=EarlyStopping, to_excel=lambda *a, **kw: None),
        }
        script = Path(__file__).resolve().parents[1] / 'Recmodel' / 'run_finetune_full.py'
        argv = [str(script), '--output_dir', str(root), '--data_dir', str(root) + '/', '--epochs', '1', *extra]
        output = io.StringIO()
        with patch.dict(sys.modules, modules), patch.object(sys, 'argv', argv), contextlib.redirect_stdout(output):
            runpy.run_path(str(script), run_name='__main__' if execute else 'import_check')
        return reads, evaluations, output.getvalue()

    def test_default_training_never_reads_or_evaluates_test_split(self):
        reads, evaluations, output = self.run_script()
        self.assertTrue(any(name.endswith('_val.txt') for name in reads))
        self.assertFalse(any(name.endswith('_test.txt') for name in reads))
        self.assertEqual(evaluations, ['validation', 'validation'])
        record = json.loads(next(line[len('AGENT_RESULT: '):] for line in output.splitlines()
                                 if line.startswith('AGENT_RESULT: ')))
        self.assertTrue(record['completed'])
        self.assertEqual(record['split'], 'validation')
        self.assertEqual(record['metrics']['NDCG@5'], 0.2)
        self.assertTrue(Path(record['checkpoint_path']).is_file())

    def test_held_out_test_requires_explicit_selection(self):
        reads, evaluations, output = self.run_script(['--eval_split', 'test'])
        self.assertTrue(any(name.endswith('_test.txt') for name in reads))
        self.assertEqual(evaluations[-1], 'test')
        self.assertIn('"split": "test"', output)

    def test_import_does_not_start_training_or_read_data(self):
        reads, evaluations, output = self.run_script(execute=False)
        self.assertEqual(reads, [])
        self.assertEqual(evaluations, [])
        self.assertNotIn('AGENT_RESULT:', output)

    def test_held_out_evaluation_does_not_resize_checkpoint_vocabulary(self):
        with self.assertRaisesRegex(ValueError, 'outside the checkpoint catalog'):
            self.run_script(['--do_eval', '--eval_split', 'test', '--checkpoint_path', 'saved.pt'], test_max=40)


if __name__ == '__main__':
    unittest.main()
