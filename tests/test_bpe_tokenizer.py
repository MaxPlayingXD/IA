import tempfile
import unittest
from pathlib import Path

from arielitoia.bpe_tokenizer import BPETokenizer


class BPETokenizerTests(unittest.TestCase):
    def test_utf8_round_trip(self):
        samples = ["hola", "¡Qué alegría!", "ArielitoIA: niño, corazón y acción.", "こんにちは"]
        tokenizer = BPETokenizer.fit(samples, vocab_size=340)
        for sample in samples:
            self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)

    def test_learns_merges_and_reduces_repeated_text(self):
        samples = ["hola mundo " * 30, "hola mundo " * 20]
        tokenizer = BPETokenizer.fit(samples, vocab_size=340)
        self.assertGreater(len(tokenizer.merges), 0)
        self.assertLess(len(tokenizer.encode(samples[0])), len(samples[0].encode("utf-8")))

    def test_save_load_keeps_encoding(self):
        samples = ["ArielitoIA aprende español.", "Hola, ¿cómo estás?"]
        tokenizer = BPETokenizer.fit(samples, vocab_size=330)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bpe.json"
            tokenizer.save(path)
            loaded = BPETokenizer.load(path)
            for sample in samples:
                self.assertEqual(loaded.encode(sample), tokenizer.encode(sample))
                self.assertEqual(loaded.decode(loaded.encode(sample)), sample)

    def test_special_markers_round_trip(self):
        tokenizer = BPETokenizer.fit(["hola", "adiós"], vocab_size=300)
        text = "<|user|>hola<|assistant|>¡Hola!<|end|>"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text), skip_special=False), text)

    def test_special_ids_are_reserved(self):
        tokenizer = BPETokenizer.fit(["hola mundo"], vocab_size=300)
        self.assertEqual((tokenizer.unk_id, tokenizer.user_id, tokenizer.assistant_id, tokenizer.end_id), (0, 1, 2, 3))


if __name__ == "__main__":
    unittest.main()
