import json
from pathlib import Path
import tempfile
import unittest

import analyze_matmul as module

class ValidationTests(unittest.TestCase):
    def run_rows(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'measurements.jsonl'
            path.write_text('\n'.join(json.dumps(row) for row in rows))
            return module.summarize(path)

    def test_interruption_rejected(self):
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.run_rows([{'type': 'metadata', 'trials': 3}])

    def test_invariance_failure_rejected(self):
        with self.assertRaisesRegex(ValueError, 'invariance'):
            self.run_rows([{'type': 'metadata', 'trials': 3}, {'type': 'complete', 'tuned_invariance_failures': 1}])

    def test_missing_comparison_rejected(self):
        rows = [{'type': 'metadata', 'trials': 3}]
        rows += [{'type': 'timing', 'shape': 'qkv_proj', 'm': 16, 'n': 4096, 'k': 2048,
                  'method': 'persistent_tuned', 'trial': i, 'us': 10, 'config': {}} for i in range(3)]
        rows += [{'type': 'complete', 'tuned_invariance_failures': 0}]
        with self.assertRaisesRegex(ValueError, 'Missing methods'):
            self.run_rows(rows)

if __name__ == "__main__":
    unittest.main()
