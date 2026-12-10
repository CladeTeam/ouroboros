import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ouroboros.io import read_samples
from ouroboros.models import MODELS
from ouroboros.cli import generation_options

ROOT = Path(__file__).resolve().parents[1]


class InputTests(unittest.TestCase):
    def test_hard500_examples(self):
        samples = read_samples(ROOT / "examples/hard500_10.json")
        self.assertEqual(len(samples), 10)
        self.assertEqual(len({sample.id for sample in samples}), 10)

    def test_text_examples_are_references(self):
        path = ROOT / "examples/petase_prompts.json"
        texts = json.loads(path.read_text())
        self.assertEqual([row["id"] for row in texts], ["petase-tier1", "petase-tier2", "petase-tier3"])
        self.assertEqual(json.loads((ROOT / "examples/petase_tier1.json").read_text()), texts[:1])
        self.assertEqual(len(read_samples(ROOT / "examples/hard500_10.json", "both")), 10)
        with self.assertRaisesRegex(ValueError, "amino-acid sequence"):
            read_samples(path)

    def test_normalize_sequence(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.json"
            path.write_text(json.dumps([{"id": "one", "seq": "M a p\nS"}]))
            self.assertEqual(read_samples(path)[0].seq, "MAPS")

    def test_reject_duplicate_ids_and_invalid_residues(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.json"
            row = {"id": "one", "seq": "MA"}
            path.write_text(json.dumps([row, row]))
            with self.assertRaisesRegex(ValueError, "duplicates id"):
                read_samples(path)
            path.write_text(json.dumps([{"id": "one", "seq": "MA1*"}]))
            with self.assertRaisesRegex(ValueError, "amino-acid sequence"):
                read_samples(path)

    def test_quickstart_help_from_another_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run([str(ROOT / "quickstart.sh"), "--help"], cwd=folder,
                                    capture_output=True, text=True, check=True)
        for model_id in MODELS:
            self.assertIn(model_id, result.stdout)
        self.assertIn("{greedy,beamsearch,sample}", result.stdout)
        self.assertIn("--lora", result.stdout)

    def check_invalid_decode_options(self, options, error):
        result = subprocess.run(
            [str(ROOT / "quickstart.sh"), "--model", "Ouroboros-92M", "--weights", "unused",
             *options], cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn(error, result.stderr)

    def test_greedy_rejects_beam_options(self):
        self.check_invalid_decode_options(["--num-beams", "4"], "greedy requires one beam")

    def test_beam_rejects_width_one(self):
        self.check_invalid_decode_options(["--decode", "beamsearch", "--num-beams", "1"], "requires at least 2")

    def test_beam_rejects_non_finite_length_penalty(self):
        self.check_invalid_decode_options(["--decode", "beamsearch", "--length-penalty", "nan"], "must be finite")

    def test_original_experiment_defaults(self):
        args = SimpleNamespace(decode=None, num_beams=None, num_return_sequences=1,
                               length_penalty=None, max_new_tokens=511,
                               temperature=1.0, top_k=40, top_p=0.9)
        self.assertEqual(generation_options(args, "prot2text")[1]["num_beams"], 1)
        decode, config = generation_options(args, "text2prot")
        self.assertEqual(decode, "sample")
        self.assertEqual((config["do_sample"], config["num_beams"], config["top_k"], config["top_p"]), (True, 4, 40, 0.9))
        args.num_return_sequences = 50
        self.assertEqual(generation_options(args, "text2prot")[1]["num_beams"], 50)

    def test_task_specific_input_requirements(self):
        rows = read_samples(ROOT / "examples/petase_prompts.json", "text2prot")
        self.assertEqual(len(rows), 3)
        with self.assertRaisesRegex(ValueError, "amino-acid sequence"):
            read_samples(ROOT / "examples/petase_prompts.json", "prot2text")
        self.assertEqual(len(read_samples(ROOT / "examples/petase_train_6.json", "both")), 6)


if __name__ == "__main__":
    unittest.main()
