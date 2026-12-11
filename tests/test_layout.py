"""Layout conversion between PyTorch (NCHW) and HailoRT (NHWC) vstreams.

These tests use fake vstream infos, so they run without HailoRT or a device.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from torch_hailo.lower import (
    _align_layout,
    _batch_size,
    _batched_shapes,
    _emulator_outputs,
    _feeds_for_vstreams,
    _match_output_shape,
    _outputs_from_result,
    _stack_outputs,
    _with_calibset_size,
)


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

    def test_device_output_is_reshaped_to_the_model_shape(self) -> None:
        # A classifier head can come back as a 4-D frame; the model returned (N, classes).
        frame = np.arange(10, dtype=np.float32).reshape(1, 1, 1, 10)
        info = _info("net/fc", (1, 1, 10))
        (out,) = _outputs_from_result({"net/fc": frame}, [info], torch.device("cpu"), [(1, 10)])
        self.assertEqual(tuple(out.shape), (1, 10))
        np.testing.assert_array_equal(out.numpy().ravel(), np.arange(10))


class BatchTest(unittest.TestCase):
    def test_batch_size_is_the_shared_first_axis(self) -> None:
        self.assertEqual(_batch_size([torch.zeros(1, 3, 4, 4)]), 1)
        self.assertEqual(_batch_size([torch.zeros(8, 3, 4, 4), torch.zeros(8, 5)]), 8)

    def test_mismatched_or_empty_batches_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "same number of frames"):
            _batch_size([torch.zeros(2, 3), torch.zeros(3, 3)])
        with self.assertRaisesRegex(ValueError, "leading frame axis"):
            _batch_size([torch.zeros(0, 3)])
        with self.assertRaisesRegex(ValueError, "leading frame axis"):
            _batch_size([torch.tensor(1.0)])

    def test_output_shapes_scale_with_the_batch(self) -> None:
        self.assertEqual(_batched_shapes([(1, 10), (1, 4, 2, 2)], 1), [(1, 10), (1, 4, 2, 2)])
        self.assertEqual(_batched_shapes([(1, 10), (1, 4, 2, 2)], 8), [(8, 10), (8, 4, 2, 2)])
        self.assertIsNone(_batched_shapes(None, 8))

    def test_output_without_a_frame_axis_cannot_be_batched(self) -> None:
        self.assertEqual(_batched_shapes([(10,)], 1), [(10,)])
        with self.assertRaisesRegex(ValueError, "no leading frame axis"):
            _batched_shapes([(10,)], 4)

    def test_frames_are_transposed_in_order(self) -> None:
        frames = np.arange(4 * 3 * 2 * 5, dtype=np.float32).reshape(4, 3, 2, 5)
        info = _info("net/input", (2, 5, 3))
        out = _align_layout(frames, info)
        self.assertEqual(out.shape, (4, 2, 5, 3))
        for index in range(4):
            np.testing.assert_array_equal(out[index], frames[index].transpose(1, 2, 0))

    def test_tensor_and_numpy_layout_paths_agree(self) -> None:
        info = _info("net/input", (4, 6, 3))
        frames = torch.randn(5, 3, 4, 6)
        expected = _align_layout(frames.numpy(), info)
        for variant in (frames, frames.contiguous(memory_format=torch.channels_last)):
            out = _align_layout(variant, info)
            self.assertIsInstance(out, torch.Tensor)
            self.assertTrue(out.is_contiguous())
            np.testing.assert_array_equal(out.numpy(), expected)

    def test_feeds_accept_channels_last_and_other_dtypes(self) -> None:
        info = _info("net/input", (4, 6, 3))
        base = torch.randn(2, 3, 4, 6)
        expected = _feeds_for_vstreams((base,), ["net/input"], [info])["net/input"]
        for variant in (
            base.contiguous(memory_format=torch.channels_last),
            base.double(),
            base.half().float(),
        ):
            feed = _feeds_for_vstreams((variant,), ["net/input"], [info])["net/input"]
            self.assertEqual(feed.dtype, np.float32)
            self.assertTrue(feed.flags["C_CONTIGUOUS"])
            again = _feeds_for_vstreams((variant.float(),), ["net/input"], [info])["net/input"]
            np.testing.assert_allclose(feed, again)
        self.assertEqual(expected.shape, (2, 4, 6, 3))

    def test_device_outputs_keep_frame_order(self) -> None:
        logits = np.arange(8 * 10, dtype=np.float32).reshape(8, 1, 1, 10)
        (out,) = _outputs_from_result(
            {"net/fc": logits}, [_info("net/fc", (1, 1, 10))], torch.device("cpu"), [(8, 10)]
        )
        self.assertEqual(tuple(out.shape), (8, 10))
        np.testing.assert_array_equal(out.numpy(), np.arange(80, dtype=np.float32).reshape(8, 10))

    def test_batched_feature_maps_become_nchw(self) -> None:
        nhwc = np.arange(3 * 4 * 5 * 2, dtype=np.float32).reshape(3, 4, 5, 2)
        (out,) = _outputs_from_result(
            {"net/out": nhwc}, [_info("net/out", (4, 5, 2))], torch.device("cpu"), [(3, 2, 4, 5)]
        )
        self.assertEqual(tuple(out.shape), (3, 2, 4, 5))
        np.testing.assert_array_equal(out[1, 1].numpy(), nhwc[1, :, :, 1])

    def test_stack_outputs_for_single_and_multiple_outputs(self) -> None:
        single = _stack_outputs([torch.zeros(1, 4), torch.ones(1, 4)])
        self.assertEqual(tuple(single.shape), (2, 4))
        pair = _stack_outputs([(torch.zeros(1, 4), torch.zeros(1, 2)), (torch.ones(1, 4), torch.ones(1, 2))])
        self.assertEqual([tuple(t.shape) for t in pair], [(2, 4), (2, 2)])
        self.assertEqual(pair[0][1].sum().item(), 4)


class MatchOutputShapeTest(unittest.TestCase):
    def test_none_leaves_the_array_alone(self) -> None:
        array = np.zeros((1, 1, 1, 10), dtype=np.float32)
        self.assertIs(_match_output_shape(array, None, channels_last=True), array)

    def test_channels_last_rank4_becomes_nchw(self) -> None:
        nhwc = np.arange(1 * 4 * 5 * 8, dtype=np.float32).reshape(1, 4, 5, 8)
        out = _match_output_shape(nhwc, (1, 8, 4, 5), channels_last=True)
        self.assertEqual(out.shape, (1, 8, 4, 5))
        np.testing.assert_array_equal(out[0, 2], nhwc[0, :, :, 2])

    def test_channels_last_square_feature_map_is_still_transposed(self) -> None:
        # (1, 4, 4, 4) is the same shape in both layouts; the DFC emits NHWC.
        nhwc = np.arange(64, dtype=np.float32).reshape(1, 4, 4, 4)
        out = _match_output_shape(nhwc, (1, 4, 4, 4), channels_last=True)
        np.testing.assert_array_equal(out, np.transpose(nhwc, (0, 3, 1, 2)))

    def test_classifier_output_loses_singleton_axes(self) -> None:
        out = _match_output_shape(np.zeros((1, 1, 1, 1000), dtype=np.float32), (1, 1000), channels_last=True)
        self.assertEqual(out.shape, (1, 1000))
        out = _match_output_shape(np.zeros((1, 1000, 1, 1), dtype=np.float32), (1, 1000), channels_last=True)
        self.assertEqual(out.shape, (1, 1000))

    def test_size_mismatch_is_an_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be reshaped"):
            _match_output_shape(np.zeros((1, 3), dtype=np.float32), (1, 4), channels_last=False)

    def test_emulator_outputs_use_recorded_shapes(self) -> None:
        out = _emulator_outputs(np.zeros((1, 1, 1, 10), dtype=np.float32), torch.device("cpu"), [(1, 10)])
        self.assertEqual(tuple(out.shape), (1, 10))

    def test_emulator_outputs_without_shapes_keep_the_old_guess(self) -> None:
        nhwc = np.zeros((1, 6, 6, 8), dtype=np.float32)
        out = _emulator_outputs(nhwc, torch.device("cpu"))
        self.assertEqual(tuple(out.shape), (1, 8, 6, 6))


class CalibsetSizeTest(unittest.TestCase):
    def test_large_calibration_raises_the_dfc_limit(self) -> None:
        calibration = {"x": np.zeros((1024, 3, 8, 8), dtype=np.float32)}
        script = _with_calibset_size("", calibration)
        self.assertEqual(script, "model_optimization_config(calibration, calibset_size=1024)\n")

    def test_line_is_appended_after_existing_commands(self) -> None:
        calibration = {"x": np.zeros((200, 3, 8, 8), dtype=np.float32)}
        script = _with_calibset_size("allow_hailo8()", calibration)
        self.assertEqual(script, "allow_hailo8()\nmodel_optimization_config(calibration, calibset_size=200)\n")

    def test_small_calibration_is_untouched(self) -> None:
        calibration = {"x": np.zeros((64, 3, 8, 8), dtype=np.float32)}
        self.assertEqual(_with_calibset_size("", calibration), "")

    def test_user_calibration_config_wins(self) -> None:
        calibration = {"x": np.zeros((500, 3, 8, 8), dtype=np.float32)}
        mine = "model_optimization_config(calibration, batch_size=4)\n"
        self.assertEqual(_with_calibset_size(mine, calibration), mine)
        mine = "model_optimization_config(calibration, calibset_size=128)\n"
        self.assertEqual(_with_calibset_size(mine, calibration), mine)


if __name__ == "__main__":
    unittest.main()
