import tempfile
import unittest
from pathlib import Path

import numpy as np

from arielitoia.data import get_batch, load_mask, load_tokens, prepare_tokens


class AssistantMaskTests(unittest.TestCase):
    def test_user_text_is_masked_and_assistant_text_is_trained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus.txt"
            corpus.write_text("\n".join(
                f"<|user|>pregunta{i}<|assistant|>respuesta{i}<|end|>"
                for i in range(20)
            ), encoding="utf-8")
            tokenizer, _, _ = prepare_tokens(
                corpus, root / "vocab.json", root / "train.npy", root / "val.npy",
                root / "train_mask.npy", root / "val_mask.npy"
            )
            tokens = load_tokens(root / "train.npy")
            mask = load_mask(root / "train_mask.npy")
            self.assertEqual(len(tokens), len(mask))
            self.assertGreater(mask.sum(), 0)
            self.assertLess(mask.sum(), len(mask))
            x, y, target_mask = get_batch(tokens, 2, 8, np.random.default_rng(3), mask)
            self.assertEqual(x.shape, y.shape)
            self.assertEqual(y.shape, target_mask.shape)
            self.assertTrue(np.all((target_mask == 0) | (target_mask == 1)))


if __name__ == "__main__":
    unittest.main()
