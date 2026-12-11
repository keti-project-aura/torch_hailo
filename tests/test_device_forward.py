"""Run a compiled HEF on a real Hailo device and compare it with the host emulator.

Skipped unless ``TORCH_HAILO_FIXTURE`` points at a directory written by
``scripts/make_device_fixture.py`` and HailoRT can see a device.
"""

from __future__ import annotations

import importlib.util
import os
import unittest

import numpy as np
import torch

from torch_hailo import HailoModel

_FIXTURE = os.environ.get("TORCH_HAILO_FIXTURE")
_HAS_HAILORT = importlib.util.find_spec("hailo_platform") is not None


def _device_visible() -> bool:
    if not _HAS_HAILORT:
        return False
    try:
        from hailo_platform import VDevice

        with VDevice():
            return True
    except Exception:
        return False


@unittest.skipUnless(_FIXTURE, "TORCH_HAILO_FIXTURE is not set")
@unittest.skipUnless(_HAS_HAILORT, "hailo_platform (HailoRT) is not installed")
class DeviceForwardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not _device_visible():
            raise unittest.SkipTest("No Hailo device is visible to HailoRT")
        golden = np.load(os.path.join(_FIXTURE, "golden.npz"))
        cls.x = torch.from_numpy(golden["x"])
        cls.reference = torch.from_numpy(golden["reference"])
        cls.emulated = torch.from_numpy(golden["emulate"])
        cls.model = HailoModel.load(os.path.join(_FIXTURE, "model"))

    def _assert_matches_host(self, out: torch.Tensor) -> None:
        # Output keeps the PyTorch layout, not the NHWC layout of the vstream.
        self.assertEqual(tuple(out.shape), tuple(self.reference.shape))
        self.assertEqual(out.dtype, torch.float32)
        # The device and the quantized emulator agree to about one int8 step.
        self.assertLess((out - self.emulated).abs().mean().item(), 0.01)
        self.assertLess((out - self.emulated).abs().max().item(), 0.05)
        # And both stay close to the PT2E reference.
        self.assertLess((out - self.reference).abs().mean().item(), 0.05)

    def test_one_shot_forward(self) -> None:
        self._assert_matches_host(self.model(self.x))

    def test_session_forward_is_repeatable(self) -> None:
        with self.model.session():
            first = self.model(self.x)
            second = self.model(self.x)
        self._assert_matches_host(first)
        self.assertTrue(torch.equal(first, second))

    def test_batched_forward_matches_single_frames(self) -> None:
        frames = torch.cat([self.x, self.x.flip(-1), self.x * 0.5, -self.x])
        with self.model.session():
            batched = self.model(frames)
            singles = torch.cat([self.model(frames[i : i + 1]) for i in range(len(frames))])
        self.assertEqual(batched.shape[0], len(frames))
        # Frame order is preserved and batching does not change the numbers.
        self.assertLess((batched - singles).abs().max().item(), 1e-6)
        self.assertFalse(torch.equal(batched[0], batched[1]))

    def test_session_cannot_be_nested(self) -> None:
        with self.model.session():
            with self.assertRaises(RuntimeError):
                with self.model.session():
                    pass


if __name__ == "__main__":
    unittest.main()
