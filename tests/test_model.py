import tempfile
import unittest
from pathlib import Path

import numpy as np

from arielitoia.config import ModelConfig
from arielitoia.model import ArielitoTransformer
from arielitoia.tokenizer import CharacterTokenizer


class TokenizerTests(unittest.TestCase):
    def test_round_trip_and_special_tokens(self):
        tokenizer = CharacterTokenizer.fit(["<|user|>hola<|assistant|>¡Qué tal!<|end|>"])
        text = "<|user|>hola<|assistant|>¡Qué tal!<|end|>"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text), skip_special=False), text)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.config = ModelConfig(vocab_size=24, block_size=12, n_layer=1, n_head=2, n_embd=8, ff_mult=2)
        self.model = ArielitoTransformer(self.config, seed=4)
        rng = np.random.default_rng(9)
        self.x = rng.integers(0, self.config.vocab_size, size=(2, 8))
        self.y = rng.integers(0, self.config.vocab_size, size=(2, 8))

    def test_forward_shape_and_finite(self):
        logits = self.model.forward(self.x)
        self.assertEqual(logits.shape, (2, 8, self.config.vocab_size))
        self.assertTrue(np.all(np.isfinite(logits)))

    def test_gradients_are_finite_and_have_same_keys(self):
        loss, grads = self.model.loss_and_gradients(self.x, self.y)
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(set(grads), set(self.model.params))
        self.assertTrue(all(np.all(np.isfinite(g)) for g in grads.values()))

    def test_assistant_mask_changes_loss_and_keeps_gradients_finite(self):
        mask = np.zeros_like(self.y, dtype=np.float32)
        mask[:, 2:6] = 1.0
        loss, grads = self.model.loss_and_gradients(self.x, self.y, mask)
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(all(np.all(np.isfinite(g)) for g in grads.values()))
        with self.assertRaises(ValueError):
            self.model.loss_and_gradients(self.x, self.y, np.zeros_like(mask))

    def test_one_gradient_step_changes_parameters(self):
        before = {key: value.copy() for key, value in self.model.params.items()}
        loss, grads = self.model.loss_and_gradients(self.x, self.y)
        from arielitoia.optimizer import AdamW
        opt = AdamW(self.model.params, learning_rate=1e-3)
        opt.step(self.model.params, grads)
        self.assertTrue(any(not np.array_equal(before[k], self.model.params[k]) for k in before))

    def test_manual_gradient_matches_finite_difference(self):
        loss, grads = self.model.loss_and_gradients(self.x[:, :4], self.y[:, :4])
        checks = [
            ("lm_head_w", (0, 0)),
            ("blocks.0.qkv_w", (0, 0)),
            ("blocks.0.proj_w", (0, 0)),
            ("blocks.0.fc_w", (0, 0)),
        ]
        eps = 1e-3
        for name, index in checks:
            parameter = self.model.params[name]
            original = float(parameter[index])
            parameter[index] = original + eps
            plus = self.model.loss_and_gradients(self.x[:, :4], self.y[:, :4])[0]
            parameter[index] = original - eps
            minus = self.model.loss_and_gradients(self.x[:, :4], self.y[:, :4])[0]
            parameter[index] = original
            numeric = (plus - minus) / (2 * eps)
            analytic = float(grads[name][index])
            relative_error = abs(numeric - analytic) / (abs(numeric) + abs(analytic) + 1e-8)
            self.assertLess(relative_error, 0.03, msg=f"Gradiente incorrecto en {name}: {relative_error}")

    def test_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.npz"
            self.model.save(path, step=17)
            loaded, step = ArielitoTransformer.load(path)
            self.assertEqual(step, 17)
            self.assertEqual(loaded.config.to_dict(), self.config.to_dict())
            for key in self.model.params:
                np.testing.assert_array_equal(self.model.params[key], loaded.params[key])


if __name__ == "__main__":
    unittest.main()
