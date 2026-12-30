import unittest

import numpy as np
import torch

from clipn import CLIPn


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.x = {0: np.eye(3), 1: np.eye(3, 4)}
        self.y = {0: np.arange(3), 1: np.arange(3)}

    def test_reload_restores_every_encoder_across_seeds(self):
        torch.manual_seed(42)
        trained = CLIPn(self.x, self.y, gpu="cpu")
        trained.fit(self.x, self.y, epochs=1, batch_size=3)
        expected = trained.predict(self.x)
        state = trained.model.state_dict()
        torch.manual_seed(43)
        restored = CLIPn(self.x, self.y, gpu="cpu")
        restored.model.load_state_dict(state, strict=True)
        actual = restored.predict(self.x)
        for ds in self.x:
            np.testing.assert_array_equal(actual[ds], expected[ds])
            self.assertIn(f"encoders.{ds}.net.0.weight", state)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_predictions_restore_on_cpu(self):
        net = CLIPn(self.x, self.y, gpu="cuda:0")
        z = net.predict(self.x)
        other = CLIPn(self.x, self.y, gpu="cpu")
        other.model.load_state_dict(net.model.state_dict(), strict=True)
        restored = other.predict(self.x)
        for ds in z:
            np.testing.assert_allclose(z[ds], restored[ds], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
