import json
import tempfile
import unittest
from pathlib import Path

from scripts.download_conversations_v5 import normalize_record
from arielitoia.corpus_v4 import prepare_v4


class ConversationV5Tests(unittest.TestCase):
    def test_normalize_ignores_system_and_preserves_turn_order(self):
        record = {"messages": [
            {"role": "system", "content": "Instrucciones"},
            {"role": "user", "content": "Hola"},
            {"role": "assistant", "content": "Hola, ¿qué tal?"},
            {"role": "user", "content": "Bien"},
            {"role": "assistant", "content": "Me alegro."},
        ]}
        text = normalize_record(record)
        self.assertIn("<|user|>Hola<|end|>", text)
        self.assertIn("<|assistant|>Hola, ¿qué tal?<|end|>", text)
        self.assertLess(text.index("Hola<|end|>"), text.index("Hola, ¿qué tal?"))
        self.assertEqual(text.count("<|user|>"), 2)
        self.assertEqual(text.count("<|assistant|>"), 2)

    def test_official_validation_is_not_mixed_into_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            knowledge = root / "knowledge.jsonl"
            train = root / "train.txt"
            validation = root / "validation.txt"
            rows = [{"id": str(i), "text": ("Texto de conocimiento suficiente. " * 12)}
                    for i in range(20)]
            knowledge.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            train.write_text("\n".join(
                "<|user|>Pregunta de entrenamiento número " + str(i) +
                "<|end|><|assistant|>Respuesta de entrenamiento detallada número " +
                str(i) + ". " * 12 for i in range(20)), encoding="utf-8")
            validation.write_text("\n".join(
                "<|user|>Pregunta reservada de validación número " + str(i) +
                "<|end|><|assistant|>Respuesta reservada de validación detallada número " +
                str(i) + ". " * 12 for i in range(20)), encoding="utf-8")
            report = prepare_v4(
                knowledge, train, root / "tokenizer.json", root / "processed",
                vocab_size=260, sample_chars=2000, seed=7,
                validation_conversations_path=validation,
            )
            self.assertEqual(report["conversation_train_documents"], 20)
            self.assertEqual(report["conversation_validation_documents"], 20)
            self.assertEqual(report["conversation_validation_source"], str(validation))
            self.assertGreater(report["splits"]["chat_val"]["loss_targets"], 0)

    def test_rejects_incomplete_conversation(self):
        self.assertIsNone(normalize_record({"messages": [
            {"role": "user", "content": "Solo una pregunta"}
        ]}))


if __name__ == "__main__":
    unittest.main()
