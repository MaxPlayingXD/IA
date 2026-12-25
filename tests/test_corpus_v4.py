import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from arielitoia.bpe_tokenizer import BPETokenizer
from arielitoia.config import ModelConfig
from arielitoia.corpus_v4 import get_masked_batch, load_array_pair, prepare_v4
from arielitoia.model import ArielitoTransformer
from arielitoia.optimizer import AdamW


class CorpusV4Tests(unittest.TestCase):
    def test_masked_batch_only_selects_windows_with_targets(self):
        tokens = np.arange(400, dtype=np.int64)
        mask = np.zeros(400, dtype=np.float32)
        mask[180:240] = 1.0
        rng = np.random.default_rng(7)
        x, y, m = get_masked_batch(tokens, mask, 4, 32, rng)
        self.assertEqual(x.shape, (4, 32))
        self.assertEqual(y.shape, (4, 32))
        self.assertEqual(m.shape, (4, 32))
        self.assertTrue(np.all(m.sum(axis=1) > 0))

    def test_prepare_splits_knowledge_and_chat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            knowledge = root / "knowledge.jsonl"
            chats = root / "conversations.txt"
            rows = []
            for i in range(100):
                rows.append({"id": str(i), "text": (f"Artículo de prueba número {i}. " * 40)})
            knowledge.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows), encoding="utf-8")
            chats.write_text("\n".join(
                f"<|user|>Hola, pregunta importante número {i}. ¿Puedes explicarme el tema con detalles? "
                f"<|end|><|assistant|>{('Respuesta de prueba número ' + str(i) + '. ') * 8}<|end|>"
                for i in range(100)), encoding="utf-8")
            report = prepare_v4(knowledge, chats, root / "tokenizer.json", root / "processed",
                                sample_chars=3000, seed=3)
            self.assertEqual(report["knowledge_documents"], 100)
            self.assertEqual(report["conversation_documents"], 100)
            self.assertGreater(report["splits"]["chat_train"]["loss_targets"], 0)
            self.assertTrue((root / "processed/v4_knowledge_val_tokens.npy").exists())

            tokenizer = BPETokenizer.load(root / "tokenizer.json")
            model = ArielitoTransformer(ModelConfig.phone_tiny(len(tokenizer.vocab)), seed=9)
            tokens, mask = load_array_pair(root / "processed", "chat_train")
            x, y, target_mask = get_masked_batch(tokens, mask, 1, model.config.block_size,
                                                  np.random.default_rng(10))
            loss, gradients = model.loss_and_gradients(x, y, target_mask)
            optimizer = AdamW(model.params, learning_rate=1e-4, clip_norm=1.0)
            optimizer.step(model.params, gradients)
            self.assertTrue(np.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
