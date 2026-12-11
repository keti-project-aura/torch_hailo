"""Tests for compile_onnx, end_node_names, and model_script_builder."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn

from torch_hailo import compile, compile_onnx
from torch_hailo.lower import (
    CompileResult,
    HailoCompileRequest,
    HailoDFCCompiler,
    _merge_model_scripts,
)


class Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.conv(x))


class FakeCompiler:
    def __init__(self) -> None:
        self.request: HailoCompileRequest | None = None
        self.builder_called_with: object | None = None

    def compile(self, request: HailoCompileRequest) -> CompileResult:
        self.request = request
        # Mimic DFC: invoke builder if present so unit tests can assert the hook.
        if request.model_script_builder is not None:
            built = request.model_script_builder(object())
            self.builder_called_with = built
            from torch_hailo.lower import _merge_model_scripts as merge

            request.model_script = merge(request.model_script or "", built)
        return CompileResult(hef=b"fake-hef", har=b"fake-har")


def _tiny_onnx(path: Path) -> None:
    model = Tiny().eval()
    example = torch.randn(1, 3, 8, 8)
    torch.onnx.export(
        model,
        example,
        str(path),
        input_names=["images"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
    )


class MergeScriptsTest(unittest.TestCase):
    def test_merge_appends_with_newline(self) -> None:
        self.assertEqual(_merge_model_scripts("a\n", "b"), "a\nb\n")
        self.assertEqual(_merge_model_scripts("", "b"), "b\n")
        self.assertEqual(_merge_model_scripts("a", ""), "a")


class EndNodeNamesTest(unittest.TestCase):
    def test_compile_forwards_end_node_names(self) -> None:
        compiler = FakeCompiler()
        ends = ["/model.22/cv2.0/cv2.0.2/Conv", "/model.22/cv3.0/cv3.0.2/Conv"]
        compile(
            Tiny().eval(),
            (torch.randn(1, 3, 8, 8),),
            [torch.randn(1, 3, 8, 8)],
            compiler=compiler,
            end_node_names=ends,
        )
        assert compiler.request is not None
        self.assertEqual(compiler.request.end_node_names, ends)

    def test_compile_forwards_model_script_builder(self) -> None:
        compiler = FakeCompiler()

        def builder(_runner: object) -> str:
            return "allocator_param(width_splitter_defuse=disabled)\n"

        compile(
            Tiny().eval(),
            (torch.randn(1, 3, 8, 8),),
            [torch.randn(1, 3, 8, 8)],
            compiler=compiler,
            model_script="normalization1 = normalization([0, 0, 0], [255, 255, 255])\n",
            model_script_builder=builder,
            optimization_level=0,
        )
        assert compiler.request is not None
        self.assertIs(compiler.request.model_script_builder, builder)
        # FakeCompiler invokes the builder and merges into model_script.
        self.assertIn("allocator_param", compiler.request.model_script or "")
        self.assertIn("normalization1", compiler.request.model_script or "")
        self.assertIn("model_optimization_flavor(optimization_level=0)", compiler.request.model_script or "")


class CompileOnnxTest(unittest.TestCase):
    def test_compile_onnx_builds_request_from_nhwc_calib(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            onnx_path = Path(directory) / "tiny.onnx"
            _tiny_onnx(onnx_path)
            compiler = FakeCompiler()
            calib = np.random.rand(4, 8, 8, 3).astype(np.float32) * 255.0
            ends = ["/conv"]
            model = compile_onnx(
                onnx_path,
                calib,
                net_name="tiny",
                end_node_names=ends,
                optimization_level=0,
                compiler=compiler,
            )
            self.assertEqual(model.hef, b"fake-hef")
            self.assertIsNone(model.reference_model)
            assert compiler.request is not None
            self.assertEqual(compiler.request.end_node_names, ends)
            self.assertTrue(compiler.request.calibration_nhwc)
            self.assertEqual(compiler.request.net_name, "tiny")
            array = next(iter(compiler.request.calibration.values()))
            self.assertEqual(array.shape, (4, 8, 8, 3))
            self.assertIn("model_optimization_flavor(optimization_level=0)", compiler.request.model_script or "")

    def test_compile_onnx_builder_merges_script(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            onnx_path = Path(directory) / "tiny.onnx"
            _tiny_onnx(onnx_path)
            compiler = FakeCompiler()

            def builder(_runner: object) -> str:
                return "change_output_activation(conv1, sigmoid)\n"

            compile_onnx(
                onnx_path,
                np.zeros((2, 8, 8, 3), dtype=np.float32),
                model_script="performance_param(compiler_optimization_level=max)\n",
                model_script_builder=builder,
                compiler=compiler,
            )
            assert compiler.request is not None
            script = compiler.request.model_script or ""
            self.assertIn("performance_param", script)
            self.assertIn("change_output_activation", script)

    def test_dfc_compiler_rejects_non_str_builder(self) -> None:
        request = HailoCompileRequest(
            onnx_path="unused.onnx",
            calibration={"x": np.zeros((1, 1, 1, 1), dtype=np.float32)},
            hw_arch="hailo8",
            net_name="n",
            input_names=["x"],
            output_names=["y"],
            input_shapes={"x": [1, 1, 1, 1]},
            model_script_builder=lambda _r: 123,  # type: ignore[arg-type, return-value]
        )

        class _Runner:
            def __init__(self, hw_arch: str) -> None:
                pass

            def translate_onnx_model(self, *args, **kwargs) -> None:
                return None

            def load_model_script(self, script: str) -> None:
                self.script = script

            def optimize(self, calib) -> None:
                return None

            def compile(self) -> bytes:
                return b"hef"

            def save_har(self, path: str) -> None:
                Path(path).write_bytes(b"har")

        with self.assertRaises(TypeError):
            HailoDFCCompiler()._compile(request, _Runner)


if __name__ == "__main__":
    unittest.main()
