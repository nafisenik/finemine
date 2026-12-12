from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_translation import compute_metrics, repetitive
import tum_translation


class TranslationRuntimeContracts(unittest.TestCase):
    def test_invalid_metric_inputs_fail_before_optional_dependency_import(self):
        for hypotheses, references in [([], []), (["a"], []), ([], ["a"])]:
            with self.assertRaises(ValueError):
                compute_metrics(hypotheses, references)

    def test_repetition_flag_includes_multiword_loops_without_dropping_text(self):
        self.assertTrue(repetitive("one two one two one two one two"))
        self.assertTrue(repetitive("word word word word"))
        self.assertFalse(repetitive("one two one two one two"))
        self.assertFalse(repetitive(""))

    def test_generated_remote_launch_and_status_code_compile(self):
        state = {"host_run": "/local/home/example/a 'quoted' run",
                 "container_run": "/mnt/example/a 'quoted' run", "results_dir": "unused"}
        compiled = []

        def check(code):
            compiled.append(compile(code, "<generated remote code>", "exec"))
            return {"checked": True}

        with patch.object(tum_translation, "remote_json", side_effect=check), \
                patch.object(tum_translation, "save_json"):
            self.assertEqual(tum_translation.launch(state), {"checked": True})
            self.assertEqual(tum_translation.status(state), {"checked": True})
        self.assertEqual(len(compiled), 2)


if __name__ == "__main__":
    unittest.main()


class DropoutIsSetAtConstruction(unittest.TestCase):
    """`--dropout` has to be a construction argument, not a later config assignment.

    Marian and M2M100 copy `config.dropout` into a float attribute on every layer while the
    model is being built and then call `F.dropout(p=self.dropout)`; there is no `nn.Dropout`
    module left to reconfigure. Setting `model.config.dropout` after `from_pretrained`
    therefore changed the recorded recipe and nothing else, and three marian runs were filed
    under `--dropout 0.3` having trained at the checkpoint's stock 0.1.

    This is a source-level guard rather than a behavioural one because transformers is not
    installed in the publishing environment; the behaviour itself was verified on the node
    (stock layer=0.1; with the kwarg layer=0.3, attn=0.3, act=0.3), and the training path
    additionally refuses to run when the value fails to reach the first layer.
    """

    def setUp(self):
        self.source = (Path(__file__).resolve().parents[1]
                       / "scripts/data_value_experiment.py").read_text(encoding="utf-8")

    def test_dropout_is_never_assigned_onto_a_built_model(self):
        self.assertNotIn('setattr(model.config, attribute, args.dropout)', self.source)
        self.assertNotIn('model.config.dropout =', self.source)

    def test_dropout_is_passed_to_from_pretrained_and_verified(self):
        self.assertIn('AutoModelForSeq2SeqLM.from_pretrained(base, dtype=torch.bfloat16, '
                      '**overrides)', self.source)
        self.assertIn('did not reach the layers', self.source)
