"""Layout conversion between PyTorch (NCHW) and HailoRT (NHWC) vstreams.

These tests use fake vstream infos, so they run without HailoRT or a device.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from torch_hailo.lower import _align_layout, _feeds_for_vstreams, _outputs_from_result


def _info(name: str, shape: tuple[int, ...], order: str = "NHWC") -> SimpleNamespace:
    # HailoRT reports a 3-D per-frame shape and a FormatOrder enum.
    return SimpleNamespace(name=name, shape=shape, format=SimpleNamespace(order=SimpleNamespace(name=order)))


class AlignLayoutTest(unittest.TestCase):
    def test_nchw_input_becomes_nhwc(self) -> None:
        array = np.arange(1 * 3 * 4 * 5, dtype=np.float32).reshape(1, 3, 4, 5)
        aligned = _align_layout(array, _info("x", (4, 5, 3)))
        self.assertEqual(aligned.shape, (1, 4, 5, 3))
        self.assertTrue(aligned.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(aligned[0, :, :, 1], array[0, 1])

    def test_square_input_is_still_transposed(self) -> None:
        # C == H == W would match both layouts; the documented contract is NCHW.
        array = np.arange(1 * 4 * 4 * 4, dtype=np.float32).reshape(1, 4, 4, 4)
        aligned = _align_layout(array, _info("x", (4, 4, 4)))
        np.testing.assert_array_equal(aligned, np.transpose(array, (0, 2, 3, 1)))

    def test_mismatched_frame_is_rejected(self) -> None:
        array = np.zeros((1, 3, 4, 5), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "NHWC frames of shape"):
            _align_layout(array, _info("x", (8, 8, 3)))

    def test_non_image_inputs_pass_through(self) -> None:
        flat = np.zeros((1, 16), dtype=np.float32)
        self.assertIs(_align_layout(flat, _info("x", (16,), order="NC")), flat)

    def test_non_nhwc_vstreams_pass_through(self) -> None:
        array = np.zeros((1, 3, 4, 5), dtype=np.float32)
        self.assertIs(_align_layout(array, _info("x", (3, 4, 5), order="NCHW")), array)


class FeedsAndOutputsTest(unittest.TestCase):
    def test_feeds_are_keyed_by_vstream_name(self) -> None:
        tensor = torch.arange(1 * 3 * 2 * 2, dtype=torch.float32).reshape(1, 3, 2, 2)
        feeds = _feeds_for_vstreams((tensor,), ["x"], [_info("net/input_layer1", (2, 2, 3))])
        self.assertEqual(list(feeds), ["net/input_layer1"])
        self.assertEqual(feeds["net/input_layer1"].shape, (1, 2, 2, 3))

    def test_nhwc_outputs_become_nchw(self) -> None:
        nhwc = np.arange(1 * 4 * 5 * 8, dtype=np.float32).reshape(1, 4, 5, 8)
        (out,) = _outputs_from_result({"net/conv": nhwc}, [_info("net/conv", (4, 5, 8))], torch.device("cpu"))
        self.assertEqual(tuple(out.shape), (1, 8, 4, 5))
        np.testing.assert_array_equal(out[0, 3].numpy(), nhwc[0, :, :, 3])

    def test_input_output_round_trip_is_identity(self) -> None:
        tensor = torch.randn(1, 3, 6, 7)
        info = _info("net/in", (6, 7, 3))
        fed = _feeds_for_vstreams((tensor,), ["x"], [info])["net/in"]
        (back,) = _outputs_from_result({"net/in": fed}, [info], torch.device("cpu"))
        self.assertTrue(torch.equal(back, tensor))

    def test_non_image_outputs_are_unchanged(self) -> None:
        logits = np.arange(10, dtype=np.float32).reshape(1, 10)
        (out,) = _outputs_from_result({"net/fc": logits}, [_info("net/fc", (10,), order="NC")], torch.device("cpu"))
        self.assertEqual(tuple(out.shape), (1, 10))


if __name__ == "__main__":
    unittest.main()
