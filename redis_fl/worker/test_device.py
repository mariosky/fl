"""Quick unit test for get_default_device logic."""
import unittest
from unittest.mock import patch, MagicMock

# neural.py runs module-level imports; we only need the function here.
# We import it from a minimal copy to avoid torch overhead if needed.


def get_default_device(partition_id=0):
    """Copy of the logic for standalone testing."""
    import torch
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        gpu_index = partition_id % num_gpus
        return torch.device(f"cuda:{gpu_index}")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TestDeviceAssignment(unittest.TestCase):

    @patch("torch.backends.mps.is_available", return_value=False)
    @patch("torch.cuda.device_count", return_value=2)
    @patch("torch.cuda.is_available", return_value=True)
    def test_two_gpus(self, _cuda_avail, _device_count, _mps_avail):
        self.assertEqual(get_default_device(0).type, "cuda")
        self.assertEqual(get_default_device(0).index, 0)
        self.assertEqual(get_default_device(1).type, "cuda")
        self.assertEqual(get_default_device(1).index, 1)
        # Cycle back
        self.assertEqual(get_default_device(2).index, 0)
        self.assertEqual(get_default_device(3).index, 1)

    @patch("torch.backends.mps.is_available", return_value=False)
    @patch("torch.cuda.device_count", return_value=1)
    @patch("torch.cuda.is_available", return_value=True)
    def test_one_gpu_fallback(self, _cuda_avail, _device_count, _mps_avail):
        self.assertEqual(get_default_device(0).index, 0)
        self.assertEqual(get_default_device(1).index, 0)  # fallback

    @patch("torch.backends.mps.is_available", return_value=True)
    @patch("torch.cuda.is_available", return_value=False)
    def test_mps(self, _cuda_avail, _mps_avail):
        dev = get_default_device(partition_id=5)
        self.assertEqual(dev.type, "mps")

    @patch("torch.backends.mps.is_available", return_value=False)
    @patch("torch.cuda.is_available", return_value=False)
    def test_cpu(self, _cuda_avail, _mps_avail):
        dev = get_default_device(partition_id=7)
        self.assertEqual(dev.type, "cpu")


if __name__ == "__main__":
    unittest.main(verbosity=2)
