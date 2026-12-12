"""Persistent offline cache identity, metadata, and precision contracts."""

import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from models.feature_cache import OfflineFeatureStore
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "transformers"}:
        raise
    torch = None


@unittest.skipIf(torch is None, "PyTorch is required")
class OfflineFeatureStoreTests(unittest.TestCase):
    def test_round_trip_rejects_stale_source_and_wrong_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "sample.wav"
            source.write_bytes(b"original audio bytes")
            store = OfflineFeatureStore(Path(directory) / "cache")
            raw = torch.arange(12, dtype=torch.float32).reshape(3, 4)
            windows = [{
                "first_token": 0, "num_tokens": 3, "time_patches": 1,
                "valid_time_patches": 1, "frequency_patches": 3,
            }]
            path = store.save(
                "beats", "evaluation", source, raw,
                {"windows": windows, "flatten_order": "time_major_frequency_minor"},
                "encoder-contract", dtype=torch.float16,
            )
            self.assertIn("beats", path.parts)
            self.assertIn("evaluation", path.parts)
            record = store.require("beats", "evaluation", source, "encoder-contract", 4)
            self.assertEqual(record["features"].dtype, torch.float16)
            torch.testing.assert_close(record["features"].float(), raw)
            self.assertEqual(record["metadata"]["windows"], windows)
            self.assertIsNone(store.load("beats", "evaluation", source, "other-contract"))
            self.assertIsNone(store.load("beats", "evaluation", source, "encoder-contract", 5))

            source.write_bytes(b"modified source audio bytes")
            self.assertIsNone(store.load("beats", "evaluation", source, "encoder-contract"))


if __name__ == "__main__":
    unittest.main()
