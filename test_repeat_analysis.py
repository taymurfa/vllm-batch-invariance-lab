"""Ensure compilation and incomplete samples cannot pass repeat validation."""

import contextlib
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import analyze_repeat


class RepeatValidationTests(unittest.TestCase):
    def fixture(self, root, timed_jit=False, omit_trial=False):
        for index, variant in enumerate(['control', 'candidate', 'candidate', 'control']):
            metadata = {key: 'fixture' for key in [
                'model', 'revision', 'vllm_commit', 'vllm_version', 'torch', 'python',
                'cuda', 'gpu', 'backend', 'dependencies', 'experiment_sha256']}
            metadata.update(type='metadata', mode='1', config={
                'variant': variant, 'driver_sha256': 'driver',
                'candidate_sha256': 'candidate', 'diagnostics_sha256': 'diagnostics'})
            rows = [metadata]
            rows.append({'type': 'prewarm', 'workers': [{'calls': 259}]})
            for batch, inputs, outputs in itertools.product([1, 8, 16], [128, 2048], [1, 128]):
                for trial in range(30):
                    if omit_trial and index == 3 and trial == 29:
                        continue
                    rows.append({'type': 'timing', 'batch': batch, 'input_tokens': inputs,
                                 'output_tokens': outputs, 'trial': trial, 'seconds': 1,
                                 'input_sha256': 'fixed'})
            rows += [{'type': 'correctness', 'match': True,
                      'reference': {'tokens': [1]}, 'observed': {'tokens': [1]}}
                     for _ in range(18)]
            configs = []
            for m in [2047, 2048, 4096, 4097]:
                config = {'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 128,
                          'num_warps': 4, 'num_stages': 4}
                if variant == 'candidate' and 2048 <= m <= 4096:
                    config.update(BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, num_warps=8, num_stages=3)
                configs.append({'m': m, 'config': config})
            rows.append({'type': 'diagnostics', 'client_gc_events': [], 'workers': [{
                'jit_events': [{'phase': {'name': 'measurement'}}] if timed_jit and index == 1 else [],
                'gc_events': [], 'qkv_boundary_configs': configs}]})
            rows.append({'type': 'complete', 'correctness_failures': 0})
            (root / f'round-{index}-mode-1.jsonl').write_text(
                '\n'.join(json.dumps(row) for row in rows))

    def run_fixture(self, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root, **kwargs)
            with patch.object(sys, 'argv', ['analyze_repeat', directory]), contextlib.redirect_stdout(io.StringIO()):
                analyze_repeat.main()
            return json.loads((root / 'validation.json').read_text())

    def test_completed_grid_passes(self):
        self.assertEqual(len(self.run_fixture()['rows']), 12)

    def test_timed_compilation_rejected(self):
        with self.assertRaisesRegex(ValueError, 'JIT events during measurement'):
            self.run_fixture(timed_jit=True)

    def test_missing_trial_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Missing timing trials'):
            self.run_fixture(omit_trial=True)


if __name__ == '__main__':
    unittest.main()
