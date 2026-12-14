import json
import tempfile
import unittest
from pathlib import Path

from analyze import summarize


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.paths = []
        for index, mode in enumerate(["0", "1", "1", "0"]):
            metadata = dict.fromkeys(
                [
                    "model",
                    "revision",
                    "vllm_commit",
                    "vllm_version",
                    "torch",
                    "python",
                    "cuda",
                    "gpu",
                    "backend",
                    "dependencies",
                    "experiment_sha256",
                ],
                "fixture",
            )
            metadata.update(type="metadata", mode=mode, config={"trials": 1})
            rows = [
                metadata,
                {
                    "type": "timing",
                    "batch": 8,
                    "input_tokens": 128,
                    "output_tokens": 16,
                    "seconds": 1.25 if mode == "1" else 1,
                    "input_sha256": "same-workload",
                },
                {"type": "complete", "correctness_failures": 0},
            ]
            path = self.directory / f"round-{index}-mode-{mode}.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows))
            self.paths.append(path)

    def change(self, index, edit):
        rows = [json.loads(line) for line in self.paths[index].read_text().splitlines()]
        edit(rows)
        self.paths[index].write_text("\n".join(json.dumps(row) for row in rows))

    def test_known_overhead(self):
        self.assertEqual(list(summarize(self.directory)), [(8, 128, 16, 1, 1.25, 25)])

    def test_rejects_incomplete_run(self):
        self.change(1, lambda rows: rows.pop())
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            list(summarize(self.directory))

    def test_rejects_failed_invariance(self):
        self.change(1, lambda rows: rows[-1].update(correctness_failures=1))
        with self.assertRaisesRegex(ValueError, "invariance failed"):
            list(summarize(self.directory))

    def test_rejects_different_model(self):
        self.change(2, lambda rows: rows[0].update(revision="different"))
        with self.assertRaisesRegex(ValueError, "Environment differs"):
            list(summarize(self.directory))

    def test_rejects_different_workload(self):
        self.change(3, lambda rows: rows[1].update(input_sha256="different"))
        with self.assertRaisesRegex(ValueError, "Prompt workload differs"):
            list(summarize(self.directory))


if __name__ == "__main__":
    unittest.main()
