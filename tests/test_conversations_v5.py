import json
import tempfile
import unittest
from pathlib import Path

from scripts.download_conversations_v5 import normalize_record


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

    def test_rejects_incomplete_conversation(self):
        self.assertIsNone(normalize_record({"messages": [
            {"role": "user", "content": "Solo una pregunta"}
        ]}))


if __name__ == "__main__":
    unittest.main()
