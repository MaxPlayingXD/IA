import unittest
import importlib.util

from arielitoia.config import ModelConfig

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch no está instalado en este entorno")
class TorchV6Tests(unittest.TestCase):
    def test_forward_shape_and_parameter_count(self):
        import torch
        from arielitoia.model_torch_v6 import TorchArielitoTransformer

        config = ModelConfig.phone_small(300)
        model = TorchArielitoTransformer(config)
        tokens = torch.randint(0, 300, (2, 32), dtype=torch.long)
        logits = model(tokens)
        self.assertEqual(tuple(logits.shape), (2, 32, 300))
        self.assertGreater(model.parameter_count(), 100000)

    def test_masked_loss_backpropagates(self):
        import torch
        from torch.nn import functional as F
        from arielitoia.model_torch_v6 import TorchArielitoTransformer

        config = ModelConfig.phone_tiny(300)
        model = TorchArielitoTransformer(config)
        x = torch.randint(0, 300, (1, 16))
        y = torch.randint(0, 300, (1, 16))
        mask = torch.zeros((1, 16))
        mask[:, 5:] = 1
        logits = model(x)
        losses = F.cross_entropy(logits.reshape(-1, 300), y.reshape(-1), reduction="none").view_as(mask)
        loss = (losses * mask).sum() / mask.sum()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.tok_emb.weight.grad)


if __name__ == "__main__":
    unittest.main()
