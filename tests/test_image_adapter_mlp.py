import tempfile
import unittest
from pathlib import Path

try:
    import torch

    from CausalCZSL.train.train_utils import init_image_adapter, load_image_adapter, save_image_adapter
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    init_image_adapter = None  # type: ignore[assignment]
    load_image_adapter = None  # type: ignore[assignment]
    save_image_adapter = None  # type: ignore[assignment]


class TestImageAdapterMLP(unittest.TestCase):
    def setUp(self) -> None:
        if torch is None:
            self.skipTest("torch is not installed")

    def test_mlp_is_identity_at_init(self) -> None:
        d = 16
        adapter = init_image_adapter(image_adapter="mlp", embedding_dim=d, device=torch.device("cpu"))
        self.assertIsNotNone(adapter)

        x = torch.randn((8, d), dtype=torch.float32)
        y = adapter(x)
        self.assertTrue(torch.allclose(x, y, atol=1e-6, rtol=0.0))

    def test_mlp_save_load_roundtrip(self) -> None:
        d = 8
        hidden = 12
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            adapter = init_image_adapter(
                image_adapter="mlp",
                embedding_dim=d,
                hidden_dim=hidden,
                dropout=0.0,
                device=torch.device("cpu"),
            )
            assert adapter is not None

            # Make it non-trivial so we can detect load.
            with torch.no_grad():
                for p in adapter.parameters():
                    p.add_(0.01 * torch.randn_like(p))

            x = torch.randn((4, d), dtype=torch.float32)
            y0 = adapter(x)

            save_path = save_image_adapter(run_dir=run_dir, adapter=adapter)
            self.assertIsNotNone(save_path)
            self.assertTrue(Path(save_path).exists())

            loaded = load_image_adapter(
                run_dir=run_dir,
                image_adapter="mlp",
                embedding_dim=d,
                hidden_dim=hidden,
                dropout=0.0,
                device=torch.device("cpu"),
                strict=True,
                warn=False,
            )
            assert loaded is not None
            y1 = loaded(x)

            self.assertTrue(torch.allclose(y0, y1, atol=1e-6, rtol=0.0))


if __name__ == "__main__":
    unittest.main()
